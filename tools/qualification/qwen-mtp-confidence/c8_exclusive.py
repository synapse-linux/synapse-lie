#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the short C8 cold owner trace against the unprofiled FAIR workload."""
import argparse
import json
from pathlib import Path

from c8_variation import durations
from decode_waits import dispatches, paired
from intervals import ACQUIRE, PP_BEGIN, PP_END, RELEASE, TG_BEGIN, TG_END
from ple_intervals import report, table
from report import check


def ownership(lines):
    """Measure eight complete cold intervals after FIFO and row validation."""
    events = [json.loads(s[10:]) for s in lines if s.startswith("G01_EVENT ")]
    spans, jobs = [], []
    start = None
    phase = ACQUIRE
    calls = 0
    for _, kind, when, _, _, rows in events:
        if kind in (TG_BEGIN, TG_END):
            check(phase == ACQUIRE, "decode inside exclusive interval")
            calls += int(kind == TG_END)
            continue
        if kind not in (ACQUIRE, RELEASE, PP_BEGIN, PP_END):
            continue
        check(kind == phase and len(rows) == 1, "incomplete cold sequence")
        job = rows[0][0]
        if kind == ACQUIRE:
            check(job not in jobs and calls == len(jobs), "owner order or missing resume")
            jobs.append(job)
            start = when
        check(job == jobs[-1], "another prompt advanced")
        if kind == RELEASE:
            check(when > start, "invalid owner clock")
            spans.append(when-start)
        phase = {ACQUIRE: PP_BEGIN, PP_BEGIN: PP_END, PP_END: RELEASE, RELEASE: ACQUIRE}[kind]
    check(len(spans) == 8 and calls >= 8 and phase == ACQUIRE, "unretired cohort")
    return spans


def replay(scope):
    prior = scope.with_name("g01-unified-q4-c8-f32-timing-20261212-r1")
    fair = report(prior, window="timing")
    cold = report(scope, window="exclusive")
    check(fair["binary_sha256"] == cold["binary_sha256"], "binary drift")
    result = {k: v for k, v in cold.items() if k != "trials"}
    result.update(fair_plan=fair["plan_sha256"], trials={})
    ledger = None
    series = {}
    for label, trial in cold["trials"].items():
        original = fair["trials"][label]
        check(trial["per_user"] == original["per_user"], "proposal drift")
        before, ref = dispatches(prior/"remote", label, original, False)
        after, rows = dispatches(scope/"remote", label, trial, False)
        series[label] = after
        if ledger is None:
            ledger = ref
        check(ledger == ref == rows, "changed row assignments")
        log = scope/"remote"/f"q4-short-{label}.stderr"
        spans = ownership(log.read_text().splitlines())
        check(all(span >= chunk["ns"] for span, chunk in zip(spans, trial["chunks"], strict=True)),
              "service outside ownership")
        item = {key: trial[key] for key in ("peak_cpu_mc", "events", "automatic_f32", "wall_ns",
                                             "offered", "accepted", "stderr_sha256", "calls")}
        item.update(owned_ns=spans, fair_ns=durations(original, before), cold_ns=durations(trial, after),
                    selected_rows=sum(len(group) for group in rows),
                    reader_wait_ns=sum(chunk["wait_ns"] for chunk in trial["chunks"]))
        result["trials"][label] = item
    result["decode_deltas"] = {}
    for order, a, b in (("ABBA", "ad", "bc"), ("BAAB", "fg", "eh")):
        delta = paired(series, a, b)
        peak = delta["largest_late_index"]
        delta["largest_late_calls"] = {k: series[k][peak] for k in a+b}
        result["decode_deltas"][order] = delta
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = replay(args.scope.resolve())
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "cold timing table drift")
    print(json.dumps(result, sort_keys=True, indent=2))
