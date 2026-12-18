#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare physical PLE offsets at matching decode positions in the December 16 controls."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from replay import RUN, replay
from timeline import audit, merged_ns, records, timeline


def load(remote, name, reference, *, frontiers=4):
    path = remote / ("timing-q4-" + name)
    lines = path.with_suffix(".stderr").read_text().splitlines()
    rows = map(json.loads, path.with_suffix(".jsonl").read_bytes().splitlines())
    _, steps = timeline(lines, [j for j in rows if j["event"] == "job"], frontiers=frontiers)
    physical = defaultdict(dict)
    for gen, _, offset, _, before, _, _, start, elapsed, *_ in records(lines, "G01_READ", 14):
        mask = 3 if offset % 4096 + 320 > 4096 else 1
        physical[gen][offset] = (before != mask, start, elapsed)
    for point, step in zip(reference, steps, strict=True):
        calls = step["calls"]
        audit(sum(c["service"] for c in calls)+step["outside"] == point["tg_ns"], "service")
        for c in calls:
            ticket = c["ticket"]
            reads = physical.pop(ticket["g"], {})
            audit(len(reads) == ticket["jobs"], "missing read")
            c["offsets"] = set(reads)
            # One millisecond is a descriptive bucket. Clip and union within
            # each reader wait so simultaneous worker stalls are charged once.
            c["long_cold"] = merged_ns(
                (max(ticket["start"], t), min(ticket["end"], t+ns))
                for cold, t, ns in reads.values() if cold and ns >= 1_000_000)
            audit(c["long_cold"] <= ticket["cold"], "overlap")
    audit(not physical, "unmatched reads")
    return [s["calls"] for s in steps]


def aggregate(calls):
    return dict(service_ns=sum(c["service"] for c in calls),
                wait_ns=sum(c["ticket"]["exposed"] for c in calls),
                reads=sum(len(c["offsets"]) for c in calls),
                cold_reads=sum(c["ticket"]["cold_reads"] for c in calls),
                cold_ns=sum(c["ticket"]["cold"] for c in calls),
                long_cold_ns=sum(c["long_cold"] for c in calls),
                touched_calls=sum(c["ticket"]["cold"] > 0 for c in calls))


def compare(a, b, depth):
    keys = ("position", "emitted", "reserved", "drafted", "accepted")
    audit(len(a) == len(b) and all(all(x[k] == y[k] for k in keys)
                                  for x, y in zip(a, b)), "different decode path")
    differing = [x["position"] for x, y in zip(a, b) if x["offsets"] != y["offsets"]]
    result = []
    for start in (depth, depth+64):
        parts = [[c for c in calls if start <= c["position"] < start+64] for calls in (a, b)]
        audit(all(sum(c["emitted"] for c in p) == 64 for p in parts), "straddled split")
        result.append(dict(calls=len(parts[0]), a=aggregate(parts[0]), b=aggregate(parts[1])))
    return dict(offset_mismatches=differing, halves=result)


def report(evidence):
    source = replay(evidence)
    data = {}
    for mode in ("ar", "mtp"):
        a, b = [load(evidence/RUN/"remote", name, source["runs"][name])
                for name in (mode+"-current-a", mode+"-current-b")]
        data[mode] = [compare(x, y, i*2048) for i, (x, y) in enumerate(zip(a, b, strict=True), 1)]
    return dict(window=source["window"], by_mode=data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), indent=2))
