#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare physical C8 pairs across opposite startup orders with unchanged executables."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_pairs
from report import check, read, sha

RUN = "g01-c8-reverse-start-20261216-r1"
PLAN = "7347eb7175d6652b31a659b054826feed5f465f5016f1b01fb5b6ec6ff391be6"
PREVIOUS = dict(strong_sha256="00d681fb997b39ff0f0cdeb36f023b22aecbd6c6ac115477e84969bfda7aa29b",
                release_sha256="1f61a89b251a5524fbb74b92d6e28a5fafcca70e06c1465d859fb08e564552a8")
NAMES = {"prior": "A", "bench": "B"}


def same_protocol(first, second):
    for key in ("model_assets", "storage", "tokens_sha256", "expected", "device", "proof", "review_sha256",
                "boot_id", "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(first[key] == second[key], "protocol mismatch: "+key)
    def relocated(x):
        return json.loads(json.dumps(x).replace("/"+first["label"]+"/", "/"+second["label"]+"/"))
    check(relocated(first["assets"]) == second["assets"], "changed executable")
    before, after = first["work"], second["work"]
    check(len(before) == len(after) == 18 and relocated(before[:2]) == after[:2], "unexpected preflight")
    for pos in range(2, 18):
        check(relocated(before[pos ^ 1]) == after[pos], "unmatched adjacent commands")


def sample_span(samples, ready_end, size):
    """Output remains at the ready boundary until all eight jobs retire in core-bench.c."""
    check(0 < ready_end < size and len(samples) >= 2, "missing ready boundary")
    previous = (-1, 0, 0, 0)
    active = []
    for sample in samples:
        check(len(sample) == 6 and all(type(v) is int and v >= 0 for v in sample[:4]),
              "missing process sample")
        ms, extent, reads, major, busy, hz = sample
        check(ms > previous[0] and previous[1] <= extent <= size and
              reads >= previous[2] and major >= previous[3], "counter reset")
        check((busy is None or 0 <= busy <= 100) and (hz is None or hz >= 0), "invalid GPU sensor")
        previous = sample
        if extent == ready_end:
            active.append(sample)
    check(len(active) >= 2, "no observed cohort interval")
    start, stop = active[0], active[-1]
    busy = [v[4] for v in active if v[4] is not None]
    hz = [v[5] for v in active if v[5] is not None]
    return dict(samples=len(active), span_ms=stop[0]-start[0],
                read_bytes=stop[2]-start[2], major_faults=stop[3]-start[3],
                first_observed_read_bytes=start[2], last_observed_read_bytes=samples[-1][2],
                median_gpu_busy_pct=median(busy) if busy else None,
                median_gpu_hz=median(hz) if hz else None)


def telemetry(remote, trial, plan):
    name = trial["name"]
    data = read(remote/(name+"-exit.json"))
    model = name.split("-")[0]
    sizes = dict(model=plan["model_assets"]["qwen_"+model]["stat"]["bytes"])
    if model == "q4":
        sizes["backing"], = [m["bytes"] for k, m in plan["storage"].items() if k.endswith("/data")]
    bounds = {}
    for when in ("before", "after"):
        reading = data["resident_"+when]
        page = reading["page_bytes"]
        check(page == 4096 and reading["elapsed_ns"] > 0 and reading["bytes"].keys() == sizes.keys(),
              "wrong residency shape")
        for source, length in sizes.items():
            n = reading["bytes"][source]
            check(0 <= n < length+page and n % page == 0, "invalid resident byte count")
        bounds[when] = reading
    path = remote/(name+".jsonl")
    with path.open("rb") as f:
        check(json.loads(f.readline())["event"] == "identity" and
              json.loads(f.readline())["event"] == "core_ready", "wrong ready position")
        ready_end = f.tell()
    active = sample_span(data["io_samples"], ready_end, path.stat().st_size)
    # Polling gives bounds. Neither clock substitutes for the benchmark phases.
    check(active["span_ms"] <= trial["elapsed_s"]*1000 + 1, "longer than observed process")
    return dict(input_bytes=sizes, resident=bounds, cohort=active)


def pairs(trials):
    """Keep initial AR, bracketing MTP and later AR distinct. Never choose a favorable run."""
    result = []
    for pos in range(0, 16, 2):
        first, second = trials[pos:pos+2]
        check(first["logical"] == second["logical"] and first["rep"] == second["rep"] and
              first["outputs"] == second["outputs"] and first["calls_by_user"] == second["calls_by_user"]
              and set([first["arm"], second["arm"]]) == set(NAMES), "incomparable cohort")
        a, b = sorted((first, second), key=lambda v:NAMES[v["arm"]])
        rows = [y-x for x,y in zip(a["prepared_ns_by_user"], b["prepared_ns_by_user"], strict=True)]
        check(len(rows) == 8, "wrong cohort size")
        result.append(dict(cell=a["logical"], rep=a["rep"], order=NAMES[first["arm"]]+NAMES[second["arm"]],
                           b_minus_a_prepared_ns=rows, first_slower=first["ns"]["prefill"] > second["ns"]["prefill"],
                           b_vs_a_pct={k:100*(a["ns"][k]/b["ns"][k]-1) for k in c8_pairs.COUNTS},
                           first_vs_second_pp_pct=100*(second["ns"]["prefill"]/first["ns"]["prefill"]-1)))
    return result


def group(old, new):
    check(len(old) == len(new) == 8, "missing pair")
    result = {}
    for model in ("q2", "q4"):
        for suffix in ("ar-a", "mtp-a", "mtp-b", "ar-b"):
            key = model+"-"+suffix
            pair = []
            for run in (old, new):
                value, = [v for v in run if v["cell"]+"-"+v["rep"] == key]
                pair.append(value)
            check(set(p["order"] for p in pair) == {"AB", "BA"}, "starting arm not reversed")
            result[key] = dict(runs=pair, first_lower_pp_both=all(p["first_slower"] for p in pair))
    return result


def reversed_trials(original, reverse):
    """Compare every process to its counterpart, including the two MTP pairs."""
    check(len(original) == len(reverse) == 16, "missing trial")
    for pos, trial in enumerate(original):
        other = reverse[pos ^ 1]
        for field in ("name", "logical", "rep", "arm", "outputs", "calls_by_user",
                      "accepted", "drafted"):
            check(trial[field] == other[field], "across-window mismatch: "+field)
    return group(pairs(original), pairs(reverse))


def preparation(sample):
    """Queue-to-ready and completion collection overlap the diagnostic phase clocks."""
    p = sample["preparation"]
    check(p["available"] is True and p["timing_valid"] is True and
          all(p[k] == 32 for k in ("submitted", "bound", "consumed", "timed_reads")) and
          all(p[k] == 0 for k in ("io_failures", "tickets", "io_outstanding", "discarded",
                                   "discarded_bytes")) and
          p["prepared_bytes"] == p["consumed_bytes"] == 671088640, "incomplete row preparation")
    keys = ("reader_active_ns", "owner_resume_ns", "observed_wait_ns", "timed_reads",
            "read_calls", "read_bytes", "cache_hits", "consumed_bytes")
    check(all(type(p[k]) is int and p[k] >= 0 for k in keys) and
          p["reader_active_ns"] > 0 and p["read_bytes"] > 0, "missing row timers or bytes")
    return {k:p[k] for k in keys}


def row_stages(remote, trials):
    out = {}
    for row in trials:
        path = remote/(row["name"]+".jsonl")
        check(sha(path) == row["log_sha256"], "changed row preparation source")
        sample, = [v for v in map(json.loads, path.read_bytes().splitlines()) if v["event"] == "sample"]
        out[row["name"]] = preparation(sample)
    return out


def report(evidence):
    prior, current = evidence/c8_pairs.RUN, evidence/RUN
    old = c8_pairs.report(evidence)
    check(old == read(prior/"result.json"), "previous summary changed")
    new = c8_pairs.comparison(evidence, current, PLAN, PREVIOUS, reverse=True)
    plan = read(current/"plan.json")
    same_protocol(read(prior/"plan.json"), plan)
    check(old["versions"] == new["versions"] and old["protocol"] == new["protocol"]
          and all(s["matched"] == s["matching_counts"] == 128 for s in (old, new)), "replay failure")
    for row in new["trials"]:
        row["observations"] = telemetry(current/"remote", row, plan)
    new["paired_orders"] = reversed_trials(old["trials"], new["trials"])
    new["row_stages"] = dict(original=row_stages(prior/"remote", old["trials"]),
                             reverse=row_stages(current/"remote", new["trials"]))
    new["original_report_sha256"] = sha(prior/"result.json")
    return new


def table(data):
    lines = ["| Model | AR pair | Initial order | Initial PP change | New order | New PP change | First slower twice |",
             "| --- | --- | --- | ---: | --- | ---: | --- |"]
    for model in ("q2", "q4"):
        for rep, label in (("a","First"), ("b","Later")):
            item = data["paired_orders"][model+"-ar-"+rep]
            original, reverse = item["runs"]
            def cells(v):
                return f"{v['order']} | {v['b_vs_a_pct']['prefill']:+.3f}%"
            both = "Yes" if item["first_lower_pp_both"] else "No"
            lines.append(f"| {model.upper()} | {label} | {cells(original)} | {cells(reverse)} | {both} |")
    readers = ["| Model | Window | Opening build | First reader (ms) | Other seven (ms) |",
               "| --- | --- | --- | ---: | ---: |"]
    for model in ("q2", "q4"):
        for i, label in enumerate(("original", "reverse")):
            order = data["paired_orders"][model+"-ar-a"]["runs"][i]["order"]
            names = c8_pairs.order(model, reverse=bool(i))
            times = [data["row_stages"][label][name]["reader_active_ns"]/1e6 for name in names]
            others = f"{min(times[1:]):.1f}–{max(times[1:]):.1f}"
            readers.append(f"| {model.upper()} | {label.title()} | {order[0]} | {times[0]:.1f} | {others} |")
    return "\n\n".join(("\n".join(lines), c8_pairs.table(data), "\n".join(readers)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "startup comparison drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
