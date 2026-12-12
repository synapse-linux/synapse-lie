#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile PLE readiness, synchronous collection and profiled dispatches."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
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
IO_PLAN = "4add2d49eb2c307275647a7a252a437dc01219887e7970e095ea8e4e439371ae"
IO_PREVIOUS = dict(release_sha256="8311ee55f9be1aefe1e01f5b8e57a3cd2032c1631c6472a2284f1456b9dabbf0",
                   strong_sha256="93cbb95dae66cdf2dd5da7735ee738d8b1cb736c2877a4516bb8fea010e0f566")


def io_deltas(records):
    """Keep process counters distinct from bytes requested by the row reader."""
    check(len(records) == 8, "missing I/O samples")
    previous = [0, 0, 0]
    deltas = []
    for i, record in enumerate(records):
        check(len(record) == 8 and record[:2] == [i, i+1], "I/O owner")
        before, after = record[2:5], record[5:]
        check(all(last <= a <= b for last, a, b in zip(previous, before, after, strict=True)),
              "I/O counter regression")
        rchar, syscr, read_bytes = (b-a for a, b in zip(before, after, strict=True))
        check(min(rchar, syscr) > 0, "missing logical reads")
        deltas.append(dict(rchar=rchar, syscr=syscr, read_bytes=read_bytes))
        previous = after
    return deltas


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


def stages(calls):
    """Reconcile every dispatch by short name, including fills and copies."""
    groups = defaultdict(list)
    for start, stop, row in calls:
        name = row["Kernel_Name"].replace("(anonymous namespace)::", "")
        short = name.split("(")[0].split("<")[0].split("::")[-1]
        check(short and start < stop, "missing dispatch")
        groups[short].append(stop-start)
    total = sum(map(sum, groups.values()))
    check(total > 0, "missing device times")
    return {name: dict(calls=len(seq), total_ns=sum(seq), share=sum(seq)/total,
                       per_token=len(seq)/(8*2048), mean_ns=mean(seq),
                       p95_ns=sorted(seq)[(95*len(seq)-1)//100])
            for name, seq in groups.items()}


def profile(root, name, chunks, *, full=False):
    def events(kind):
        with (root/(name+"_"+kind+"_trace.csv")).open(newline="") as src:
            for row in csv.DictReader(src):
                yield int(row["Start_Timestamp"]), int(row["End_Timestamp"]), row
    bounds = sorted((x, y) for x, y, r in events("marker_api") if r["Function"] == "lie.c8.prefill")
    expected = 8 if full else 3
    check(len(bounds) == expected and all(a[1] < b[0] for a, b in zip(bounds, bounds[1:])), "ranges")
    calls = list(events("kernel"))
    seen = 0
    for marker, chunk in zip(bounds, chunks[:expected], strict=True):
        group = [k for k in calls if marker[0] <= k[0] < marker[1]]
        kernels = [(x, y, r["Kernel_Name"]) for x, y, r in group]
        stats = chunk["profile"] = kernel_stats(marker, kernels, chunk)
        if full:
            keys = ["Kernel_Name"] + [kind+"_Size_"+axis for kind in ("Grid", "Workgroup")
                                      for axis in "XYZ"]
            signature = [[r[k] for k in keys] for _, _, r in sorted(group, key=lambda x: int(x[2]["Dispatch_Id"]))]
            stats["dispatch_sha256"] = sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
            stats["wait_outside_min_ns"] = chunk["wait_ns"]-stats["wait_kernel_max_ns"]
            stats["wait_outside_max_ns"] = chunk["wait_ns"]-stats["wait_kernel_min_ns"]
        seen += len(group)
    check(seen == len(calls), "unassigned kernel")
    if full:
        return stages(calls)


def report(scope, *, full=False):
    prior = IO_PREVIOUS if full else PREVIOUS
    plan, receipt, checked = sealed(scope, IO_PLAN if full else PLAN, prior)
    root = scope/"remote"
    base = scope.with_name("g01-unified-q4-seed-transfer-c8-20261212-r1")
    reference = scope.with_name("g01-unified-q4-prefill-policy-20261212-r1")/"plan.json"
    previous = scope.with_name("g01-unified-q4-ple-intervals-20261212-r1" if full else
                               "g01-unified-q4-serving-20261212-r1")/"remote"
    build = scope.with_name("g01-unified-q4-ple-io-build-20261212-r1" if full else
                            "g01-unified-q4-ple-intervals-build-20261212-r2")
    check(sha(base/"plan.json") == TRANSFER and sha(reference) == INTERVALS
          and sha(previous/"release.json") == prior["release_sha256"]
          and sha(previous/"strong-closure.json") == prior["strong_sha256"]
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
    order = "abcd" if full else "abcdpq"
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate"]+["q4-short-"+k for k in order], "order")
    trials = {}
    for w in plan["work"][1:]:
        name = w["name"]
        label = name[-1]
        review = checked["results"][name]
        traced = full or label in "pq"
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
        lines = (root/(name+".stderr")).read_text().splitlines()
        rows = [json.loads(s[8:]) for s in lines if s.startswith("G01_PLE ")]
        origin = read(root/(name+"-exit.json"))["started_monotonic_ns"]
        chunks = data["chunks"]
        check(len(chunks) == len(rows) == 8 and data["before_three_rows_chunks"] == 3 and
              [c["user"] for c in chunks] == list(range(8)), "unexpected prefill order")
        for i, (row, chunk) in enumerate(zip(rows, chunks, strict=True)):
            chunk.update(measure(row, i, chunk, origin))
        check(sum(c["reader_ns"] for c in chunks) == data["preparation"]["reader_active_ns"],
              "reader clock mismatch")
        if traced:
            timing = profile(root, name, chunks, full=full)
        if full:
            data["stages"] = timing
            check(review["io_intervals"] == 8, "I/O scope")
            counters = io_deltas([json.loads(s[7:]) for s in lines if s.startswith("G01_IO ")])
            for chunk, delta in zip(chunks, counters, strict=True):
                chunk["process_io"] = delta
            # The preparation snapshot is a lifetime total for the shared
            # reader, including work outside all eight prefill brackets.
            prep = data["preparation"]
            check(prep["read_bytes"] == 320*prep["read_calls"] > 0, "unexpected BF16 row traffic")
            data["process_io_sum"] = {key: sum(c[key] for c in counters) for key in counters[0]}
            data["rchar_minus_lifetime_reader_bytes"] = data["process_io_sum"]["rchar"]-prep["read_bytes"]
            data["syscr_minus_lifetime_reader_calls"] = data["process_io_sum"]["syscr"]-prep["read_calls"]
        data["first_three_ms"] = {key: mean(x[key] for x in chunks[:3])/1e6 for key in
                                  ("ns", "reader_ns", "wait_ns", "pending_ns", "stage_other_ns", "nonwait_ns")}
        trials[label] = data
    return dict(**receipt, source=FIX, diagnostic=True, promoted=False, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--io", action="store_true", help="Replay the eight-range process I/O window")
    args = parser.parse_args()
    print(json.dumps(report(args.scope.resolve(), full=args.io), sort_keys=True, indent=2))
