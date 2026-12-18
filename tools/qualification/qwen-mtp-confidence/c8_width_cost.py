#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Account for C8 decode service once, retaining row membership separately."""
import argparse
from collections import Counter
import json
from pathlib import Path

import c8_integrated_result as integrated
from report import check, read, sha

WIDTH = 8
OUTPUT = 128


def timeline(lines):
    """Use only the separate probes to locate output tokens by call width."""
    calls = Counter()
    tokens = Counter()
    stages = {k: [] for k in ("start", "full", "tail")}
    for line in lines:
        if not line.startswith("G01_HTTP trace "):
            continue
        _, event, status, n, *payload = map(int, line.split()[2:])
        if event != 4:
            continue
        check(not status and 1 <= n <= WIDTH and len(payload) == 4*n, "invalid decode end")
        members = [i for i in range(1, WIDTH+1) if i <= 1+len(stages["start"]) and tokens[i] < OUTPUT]
        check(payload[::4] == members, "hole or row misordering")
        phase = "start" if len(stages["start"]) < WIDTH-1 else "full" if n == WIDTH else "tail"
        if phase == "start":
            check(n == len(stages[phase])+1, "wrong ramp")
        for i in range(0, len(payload), 4):
            user, pos, emitted, error = payload[i:i+4]
            tokens[user] += emitted
            calls[user] += 1
            check(not error and 1 <= emitted <= 2 and pos == 8192+tokens[user] and
                  tokens[user] <= OUTPUT, "invalid output position")
        stages[phase].append((n, sum(payload[2::4])))
    check(len(tokens) == WIDTH and set(tokens.values()) == {OUTPUT} and
          all(stages.values()), "incomplete cohort")
    return dict(calls_by_user=[calls[i] for i in range(1, WIDTH+1)],
                stages={k: dict(calls=len(v), tokens=sum(t for _, t in v),
                                widths=dict(sorted(Counter(n for n, _ in v).items())))
                        for k, v in stages.items()})


def ledger(rows, sample, trace):
    service = sample["decode_service"]
    calls = [r["decode_calls"] for r in rows]
    check([r["user"] for r in rows] == list(range(WIDTH)) and calls == trace["calls_by_user"]
          and all(r["output_tokens"] == OUTPUT for r in rows), "user alignment")
    singles = sample["decode_single_calls"]
    stages = list(trace["stages"].values())
    check(service["calls"] == sample["decode_batches"]+singles == sum(p["calls"] for p in stages)
          and sum(calls) == sample["decode_batch_rows"]+singles
          and singles == sum(p["widths"].get(1, 0) for p in stages)
          and service["tokens"] == WIDTH*OUTPUT == sum(p["tokens"] for p in stages),
          "batch accounting")
    total = service["duration_ns"]
    by_user = [j["decode_ns"] for j in rows]
    check(sample["diagnostics"]["valid"] and sample["diagnostics"]["decode_ns"] == total
          and all(type(t) is int and 0 < t <= total for t in by_user)
          and total <= sum(by_user) <= WIDTH*total, "invalid service clocks")
    # core_decode_dispatch.c credits the entire interval to every participant.
    # This sum has units of row-ns. It must never be treated as elapsed time.
    return dict(service_ns=total, per_user_ns=by_user)


def summary(trials):
    service = sum(t["service_ns"] for t in trials)
    occupied = sum(sum(t["per_user_ns"]) for t in trials)
    return dict(mean_rows=occupied/service, service_ms=service/len(trials)/1e6,
                selected_ms=occupied/(WIDTH*len(trials))/1e6,
                unselected_ms=(WIDTH*service-occupied)/(WIDTH*len(trials))/1e6)


def report(evidence):
    source = integrated.report(evidence)
    base = evidence/integrated.RUN/"remote"
    arms = {}
    for arm in integrated.LABELS:
        path = base/f"q2-{arm}-0-probe.stderr"
        trace = timeline(path.read_text().splitlines())
        trials = []
        for prior in source["trials"]:
            if prior["arm"] != arm:
                continue
            name = prior["name"]
            rows = integrated.first.rows(base, name)
            sample, = [r for r in rows if r["event"] == "sample"]
            item = ledger([r for r in rows if r["event"] == "job"], sample, trace)
            check(item["service_ns"] == prior["service_ns"] and
                  sha(base/(name+".jsonl")) == prior["log_sha256"], "wrong timed trial")
            trials.append(dict(name=name, **item))
        check(len(trials) == 4, "incomplete balanced group")
        arms[arm] = dict(probe_sha256=sha(path), probe=trace, trials=trials, **summary(trials))
    return dict(window=source["window"], build=source["build"], policy=source["policy"], arms=arms)


def table(data):
    lines = ["| Halo Q2 C8 | Mean rows | Service ms | Selected ms | Unselected ms | Probe calls start / full / tail | Probe IDs start / full / tail |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in integrated.LABELS.items():
        a = data["arms"][arm]
        fields = [label] + [f"{a[k]:.2f}" for k in ("mean_rows", "service_ms", "selected_ms", "unselected_ms")]
        for metric in ("calls", "tokens"):
            fields.append(" / ".join(str(a["probe"]["stages"][k][metric]) for k in ("start", "full", "tail")))
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "width table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
