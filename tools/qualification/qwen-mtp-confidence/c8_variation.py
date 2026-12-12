#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay eight unchanged Q4 MTP cohorts and the original attention orders."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from decode_waits import LIMIT, dispatches, reservations, summarize
from ple_intervals import report
from report import check, read

ORDER = "abcdefgh"
METRICS = {"pp": "Prefill", "tg": "All decode", "early": "First 7",
           "late": "Last 90", "full": "Width 8"}


def contrast(a, b):
    """Signed duration difference, with the pair mean as denominator."""
    check(a > 0 and b > 0, "missing duration")
    return Fraction(2*(a-b), a+b)


def distribution(values):
    """All three partitions of each four-run subset. Partitions overlap."""
    check(len(values) == 8 and all(v > 0 for v in values), "need eight positive observations")
    differences = []
    for a, b, c, d in combinations(values, 4):
        differences.extend((abs(contrast(a+b, c+d)), abs(contrast(a+c, b+d)),
                            abs(contrast(a+d, b+c))))
    differences.sort()
    p95 = differences[(95*len(differences)+99)//100-1]
    center = median(differences)
    m = median(values)
    return dict(observations=len(values), median_ns=m, mad_ns=median(abs(v-m) for v in values),
                partitions=len(differences), median_pct=float(100*center),
                mad_pct=float(100*median(abs(v-center) for v in differences)),
                p95_pct=float(100*p95), max_pct=float(100*differences[-1]))


def durations(trial, calls):
    widths = [r["width"] for r in calls]
    check(len(calls) == 97 and widths[:7] == list(range(1, 8))
          and widths[7:71] == [8]*64 and all(0 < n < 8 for n in widths[71:]),
          "unexpected decode phases")
    times = [r["ns"] for r in calls]
    split = trial["decode_partition"]
    check(all(t > 0 for t in times) and sum(times) == trial["decode_ns"]
          and widths == split["widths"] and split["calls_before"] == 7
          and sum(times[:7]) == split["before_ns"] and sum(times[7:]) == split["after_ns"],
          "phase accounting")
    return dict(pp=trial["prefill_ns"], tg=sum(times), early=sum(times[:7]),
                late=sum(times[7:]), full=sum(times[7:71]))


def paired(trials, metric):
    result = {}
    for name, a, b in (("ABBA", "bc", "ad"), ("BAAB", "eh", "fg")):
        sums = [sum(trials[k][metric] for k in pair) for pair in (a, b)]
        result[name] = float(100*contrast(*sums))
    return result


def replay(scope):
    previous = scope.with_name("g01-unified-q4-c8-f32-timing-20261212-r1")
    timing = report(previous, window="timing")
    generic = report(scope, window="generic")
    check(not timing["follow_up"] and not generic["promoted"]
          and generic["binary_sha256"] == timing["binary_sha256"], "decision or binary drift")
    plans = [read(folder/"plan.json") for folder in (previous, scope)]
    check(plans[0]["build_proof"] == plans[1]["build_proof"], "different build")
    ledger = None
    traces, clocks = {}, {}
    for name, folder, data in (("timing", previous, timing), ("generic", scope, generic)):
        traces[name], clocks[name] = {}, {}
        check(list(data["trials"]) == list(ORDER), "wrong order")
        for label, trial in data["trials"].items():
            check(trial["automatic_f32"] == (name == "timing" and label in "bceh")
                  and not trial["splits"] and "stages" not in trial
                  and trial["per_user"] == timing["trials"]["a"]["per_user"], "changed workload")
            rows, signature = dispatches(folder/"remote", label, trial, False)
            if ledger is None:
                ledger = signature
            check(signature == ledger, "changed dispatch ledger")
            traces[name][label] = rows
            clocks[name][label] = durations(trial, rows)

    reference = [median(traces["timing"][k][i]["ns"] for k in "adfg") for i in range(97)]
    stats = {}
    for metric in METRICS:
        stats[metric] = distribution([trial[metric] for trial in clocks["generic"].values()])
        stats[metric]["original_pct"] = paired(clocks["timing"], metric)
    return dict(**{k: v for k, v in generic.items() if k != "trials"},
                timing_plan=timing["plan_sha256"], reservations=reservations(traces),
                durations_ns=clocks, dispersion=stats, threshold_ns=LIMIT,
                controls={k: summarize(rows, reference) for k, rows in traces["generic"].items()})


def table(result):
    lines = ["| Phase | Median ms | MAD ms | Median gap | MAD of gaps | p95 gap | Original ABBA | Original BAAB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, name in METRICS.items():
        s = result["dispersion"][key]
        old = s["original_pct"]
        lines.append(f'| {name} | {s["median_ns"]/1e6:.2f} | {s["mad_ns"]/1e6:.2f} | '
                     f'{s["median_pct"]:.3f}% | {s["mad_pct"]:.3f}% | {s["p95_pct"]:.3f}% | '
                     f'{old["ABBA"]:+.3f}% | {old["BAAB"]:+.3f}% |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = replay(args.scope.resolve())
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "Q4 variability table drift")
    print(json.dumps(data, sort_keys=True, indent=2))
