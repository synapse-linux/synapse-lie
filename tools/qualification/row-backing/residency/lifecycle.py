#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile checkpoint timers with the C1 client boundary and physical reads."""
import argparse
import json
from pathlib import Path
import re

import context_owner as base
import segments
from report import check, read
from timeline import records

PHASES = ("restore", "prefill", "capture", "decode")
GROW = re.compile(r"G01_GROW previous=(\d+) end=(\d+) segments=2 added=(\d+) start=(\d+) stop=(\d+)")


def boundary(job, wall, first):
    """The first observed token follows at least one complete inference call."""
    queue = job["queue_ns"]
    restore, pp, capture, tg = [job[f"checkpoint_{k}_ns"] for k in PHASES]
    total, seen = job["total_ns"], job["first_token_ns"]
    check(job["queue_timing_valid"] and 0 <= queue and 0 < first <= tg and
          0 <= restore and 0 <= capture and 0 < pp and 0 < seen <= total <= wall,
          "invalid C1 clock")
    outer = total - queue - restore - pp - capture - tg
    # Delayed observation can only widen the upper bound. In particular do
    # not charge the first call again inside the post-decode tail.
    upper = min(outer, seen - queue - restore - pp - capture - first)
    check(0 <= upper <= outer, "overlapping client phases")
    return dict(queue=queue, outside=outer, before_upper=upper, after_lower=outer-upper,
                client=total, extra_sample=wall-total, first=seen, first_call=first)


def cover(growth, match, prompt, call, point):
    """Use monotonic events to test attribution independently of the depth."""
    check(match is not None, "malformed extension")
    previous, end, size, start, stop = map(int, match.groups())
    check((previous, end, size, stop-start) == tuple(growth[k] for k in ("previous", "end", "added", "ns"))
          and start < stop, "inconsistent extension")
    submit, ready, collected, wait = prompt[4:8]
    if growth["phase"] == "decode":
        check(call[2] <= start and stop <= call[3], "extension outside first decode")
    elif growth["phase"] == "prefill":
        check(submit <= start and stop <= wait <= collected and stop <= call[2],
              "extension outside reader preparation")
        return max(0, min(stop, ready)-start)
    else:
        check(growth["phase"] == "restore" and stop <= submit and stop-start <= point["restore"],
              "extension outside restore")
    return 0


def read_bounds(samples, size):
    """Bracket process read_bytes at core_ready publication using complete polls."""
    check(size > 0 and samples, "missing readiness observations")
    last = before = 0
    after = None
    for row in samples:
        _, length, count, _, _, _, start, stop = row
        check(last <= start <= stop and count >= before, "invalid readiness poll")
        last = stop
        # The supervisor reads /proc/io before it stats the JSONL file.
        # A later poll gives the first guaranteed upper bound.
        if length < size:
            check(after is None, "shrinking log")
            before = count
        elif after is None:
            after = count
        else:
            check(count >= after, "shrinking read counter")
            return [before, count]
    raise ValueError("unbracketed core readiness")


def arm(path, run):
    raw = path.with_suffix(".jsonl").read_bytes().splitlines(keepends=True)
    events = list(map(json.loads, raw))
    def rows(name):
        return [r for r in events if r["event"] == name]
    ready, = rows("core_ready")
    check(ready["load_to_ready_ns"] == run["ns"]["load"], "ready clock")
    size = sum(map(len, raw[:events.index(ready)+1]))
    status = read(path.parent/(path.name+"-exit.json"))
    bounds = read_bounds(status["io_samples"], size)
    lines = path.with_suffix(".stderr").read_text().splitlines()
    calls = [json.loads(s[7:]) for s in lines if s.startswith("G01_TG ")]
    prompts = [r for r in records(lines, "G01_WALK", 12) if r[1] == 32768]
    matches = [GROW.fullmatch(s) for s in lines if s.startswith("G01_GROW ")]
    costs = []
    offset = 0
    for i, (p, j, sample, prompt) in enumerate(zip(run["points"], rows("job"), rows("sample"),
                                                prompts, strict=True)):
        call = calls[offset]
        check(call[0] == offset and call[1] == 1 and j["decode_calls"] > 0 and
              sample["users"] == 1 and j["total_ns"] == p["request"], "wrong C1 job")
        entry = boundary(j, sample["wall_ns"], call[3]-call[2])
        offset += j["decode_calls"]
        extension = run["owner"][i].get("growth") if run["owner"] else None
        if extension:
            check(matches, "missing extension")
            overlap = cover(extension, matches.pop(0), prompt, call, p)
            entry.update(growth=extension["ns"], phase=extension["phase"], during_reader=overlap)
        costs.append(entry)
    check(not matches and offset == len(calls), "unbound lifetime measurements")
    sums = {field:sum(r[field] for r in costs) for field in ("queue", "outside", "before_upper",
                                                           "after_lower", "client", "extra_sample")}
    check(sums["client"] == run["ns"]["request"], "wrong total")
    sums["load_and_jobs"] = run["ns"]["load"]+sums["client"]
    sums["restore_growth"] = sum(r["growth"] for r in costs if r.get("phase") == "restore")
    sums["restore_remainder"] = run["ns"]["restore"]-sums["restore_growth"]
    return dict(start_residency=status["resident_before"]["bytes"], ready_io_bounds=bounds,
                ns=sums, samples=costs)


def compare(evidence, source):
    def group(mode, record):
        runs = {k:arm(evidence/source["name"]/"remote"/f"timing-q4-{mode}-{k}", run)
                for k, run in record["runs"].items()}
        deltas = {}
        for tag in "ab":
            a, b = [runs[arm_name+"-"+tag]["ns"] for arm_name in ("eager", "pages")]
            deltas[tag] = {k:b[k]-a[k] for k in a}
        return dict(runs=runs, paired_delta_ns=deltas)
    return dict(window=source["data"]["window"], modes={m:group(m, v) for m,v in source["data"]["modes"].items()})


def report(evidence, validation):
    short = base.report(evidence)
    longer = segments.report(evidence, validation)
    return dict(schema="g01.q4.lifecycle.v1", promoted=False,
                walks={name:compare(evidence, dict(name=path, data=result))
                       for name, path, result in (("8K", base.RUN, short), ("20K", segments.RUN, longer))})


def table(result):
    yield "| Walk | Mode | Pair | Outside phases | Restore growth | Other restore | All requests | Load and requests |"
    yield "|---|---|---|---:|---:|---:|---:|---:|"
    for name, walk in result["walks"].items():
        for mode, value in walk["modes"].items():
            for tag, delta in value["paired_delta_ns"].items():
                cols = [name, mode.upper(), tag]
                cols.extend(f"{delta[k]/1e6:+.2f}" for k in
                            ("outside", "restore_growth", "restore_remainder", "client", "load_and_jobs"))
                yield "| "+" | ".join(cols)+" |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence, args.validation)
    if args.check_table:
        check(args.check_table.read_text().count("\n".join(table(data))) == 1, "table mismatch")
    print(json.dumps(data, indent=2))
