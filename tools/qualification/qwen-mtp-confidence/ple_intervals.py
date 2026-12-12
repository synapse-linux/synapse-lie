#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile PLE readiness, synchronous collection and profiled dispatches."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from intervals import PLAN as INTERVALS, case, oracle, TRANSFER
from q4_gate import sealed
from reads import FIX
from report import check, read, sha

PLAN = "4b336d8fb4d8334ba19704564449623f0740c679f5752f3a317ac86581cfd605"
PREVIOUS = dict(release_sha256="8c3a988365431ccf47fe0b0e50eabb022d127f9e68cd5ae80968ad501344be0d",
                strong_sha256="aa8c841cce10c5fc6006c97b7bcf132080bd6142b52e55823660e4f8e7bc9f51")


def measure(row, ordinal, chunk, base):
    """Time the call the owner could actually block on. Already collected tickets skip wait."""
    index, tag, rows, elements, submitted, ready, start, begin, left, right, end, finish = row
    check((index, tag, rows, elements) == (ordinal, chunk["user"]+1, 32768, 5242880),
          "unexpected user or PLE shape")
    check(0 < submitted <= ready <= end and submitted <= start <= begin <= end <= finish
          and base+chunk["offset_ns"] <= start and finish-start <= chunk["ns"], "clock order")
    if left == right == 0:
        check(ready <= begin, "missing wait")
        left = right = begin
    check(begin <= left <= right <= end and ready <= right, "impossible read")
    return dict(reader_ns=ready-submitted, call_ns=finish-start, wait_ns=right-left,
                pending_ns=max(0, ready-left), wait_offset_ns=left-start,
                stage_other_ns=end-begin-(right-left), after_wait_ns=end-right,
                nonwait_ns=chunk["ns"]-(right-left))


def union_ns(spans, lo, hi):
    """Count overlapping kernel ranges once, clipped to one half-open interval."""
    total, last = 0, lo
    for start, stop in sorted(spans):
        check(start < stop, "invalid kernel interval")
        total += max(0, min(stop, hi)-max(start, last))
        last = max(last, stop)
    return total


def kernel_stats(marker, calls, measurement):
    # The marker encloses the measured call. Bound the placement of wait
    # using the two edges, without assuming matching clock epochs.
    start, stop = marker
    span = stop-start
    slack = span-measurement["call_ns"]
    check(0 <= slack <= 1_000_000, "unreconciled marker clocks")
    a = start+measurement["wait_offset_ns"]
    b = a+measurement["wait_ns"]
    spans = [(x, y) for x, y, _ in calls]
    check(spans and all(start <= x < y <= stop for x, y in spans), "kernel outside marker")
    service = Counter()
    for x, y, name in calls:
        service[name] += y-x
    return dict(marker_ns=span, uncertainty_ns=slack, kernels=len(spans),
                kernel_union_ns=union_ns(spans, start, stop),
                wait_kernel_min_ns=union_ns(spans, a+slack, b),
                wait_kernel_max_ns=min(b-a, union_ns(spans, a, b+slack)),
                top_dispatch_ns=service.most_common(5))


def profile(root, name, chunks):
    def events(kind):
        with (root/(name+"_"+kind+"_trace.csv")).open(newline="") as src:
            for row in csv.DictReader(src):
                yield int(row["Start_Timestamp"]), int(row["End_Timestamp"]), row
    bounds = sorted((x, y) for x, y, r in events("marker_api") if r["Function"] == "lie.c8.prefill")
    check(len(bounds) == 3 and all(a[1] < b[0] for a, b in zip(bounds, bounds[1:])), "ranges")
    calls = [(x, y, r["Kernel_Name"]) for x, y, r in events("kernel")]
    seen = 0
    for marker, chunk in zip(bounds, chunks[:3], strict=True):
        group = [k for k in calls if marker[0] <= k[0] < marker[1]]
        chunk["profile"] = kernel_stats(marker, group, chunk)
        seen += len(group)
    check(seen == len(calls), "unassigned kernel")


def report(scope):
    plan, receipt, checked = sealed(scope, PLAN, PREVIOUS)
    root = scope/"remote"
    base = scope.with_name("g01-unified-q4-seed-transfer-c8-20261212-r1")
    reference = scope.with_name("g01-unified-q4-prefill-policy-20261212-r1")/"plan.json"
    previous = scope.with_name("g01-unified-q4-serving-20261212-r1")/"remote"
    build = scope.with_name("g01-unified-q4-ple-intervals-build-20261212-r2")
    check(sha(base/"plan.json") == TRANSFER and sha(reference) == INTERVALS
          and sha(previous/"release.json") == PREVIOUS["release_sha256"]
          and sha(previous/"strong-closure.json") == PREVIOUS["strong_sha256"]
          and checked["diagnostic"] and not checked["promoted"],
          "baseline binding")
    old = read(reference)
    check(plan["benchmark"] == old["benchmark"] and plan["model_assets"] == old["model_assets"]
          and plan["references"]["short"] == old["references"]["short"], "input drift")
    proof = plan["build_proof"]
    check(proof == dict(read(build/"proof.json"), binary_sha256=receipt["binary_sha256"]) and
          proof["original"] == old["assets"]["candidate"]["sha256"] and
          proof["source_sha256"] == old["build_proof"]["source_sha256"] and
          all(sha(build/f) == h for f, h in proof["inputs"].items()) and
          proof["binary_sha256"] == receipt["binary_sha256"] and
          proof["hip_fatbin_sha256"] == read(base/"plan.json")["build_proof"]["hip_fatbin_sha256"],
          "build drift")
    ref = oracle(base/"remote/q4-short-ar.jsonl")
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate"]+["q4-short-"+k for k in "abcdpq"], "order")
    trials = {}
    for w in plan["work"][1:]:
        name = w["name"]
        label = name[-1]
        review = checked["results"][name]
        traced = label in "pq"
        check(review["profiled"] == traced == ("--kernel-trace" in w["argv"]), "profile mix")
        baseline = old["work"][1+"abcd".index({"p": "a", "q": "b"}.get(label, label))]
        args, env = w["argv"], dict(w["env"])
        if traced:
            args = args[args.index("--")+1:]
            check(env.pop("LIE_DIAG_C8_ROCTX").endswith("librocprofiler-sdk-roctx.so"), "ROCtx")
        check(env == baseline["env"] and
              [arg.replace(plan["label"], old["label"]).replace(name+".jsonl", baseline["name"]+".jsonl")
               for arg in args] == baseline["argv"], "frontend drift")
        data = case(root, plan, w, ref, review, mtp_build=FIX)
        rows = [json.loads(s[8:]) for s in (root/(name+".stderr")).read_text().splitlines()
                if s.startswith("G01_PLE ")]
        origin = read(root/(name+"-exit.json"))["started_monotonic_ns"]
        chunks = data["chunks"]
        check(len(chunks) == len(rows) == 8 and data["before_three_rows_chunks"] == 3 and
              [c["user"] for c in chunks] == list(range(8)), "unexpected prefill order")
        for i, (row, chunk) in enumerate(zip(rows, chunks, strict=True)):
            chunk.update(measure(row, i, chunk, origin))
        check(sum(c["reader_ns"] for c in chunks) == data["preparation"]["reader_active_ns"],
              "reader clock mismatch")
        if traced:
            profile(root, name, chunks)
        data["first_three_ms"] = {key: mean(x[key] for x in chunks[:3])/1e6 for key in
                                  ("ns", "reader_ns", "wait_ns", "pending_ns", "stage_other_ns", "nonwait_ns")}
        trials[label] = data
    return dict(**receipt, source=FIX, diagnostic=True, promoted=False, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(report(parser.parse_args().scope.resolve()), sort_keys=True, indent=2))
