#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile PLE readiness, synchronous collection and profiled dispatches."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from intervals import PLAN as INTERVALS, case, oracle, timeline, TRANSFER
from q4_gate import sealed
from reads import FIX
from report import check, read, sha

PLAN = "4b336d8fb4d8334ba19704564449623f0740c679f5752f3a317ac86581cfd605"
PREVIOUS = dict(release_sha256="8c3a988365431ccf47fe0b0e50eabb022d127f9e68cd5ae80968ad501344be0d",
                strong_sha256="aa8c841cce10c5fc6006c97b7bcf132080bd6142b52e55823660e4f8e7bc9f51")
IO_PLAN = "4add2d49eb2c307275647a7a252a437dc01219887e7970e095ea8e4e439371ae"
IO_PREVIOUS = dict(release_sha256="8311ee55f9be1aefe1e01f5b8e57a3cd2032c1631c6472a2284f1456b9dabbf0",
                   strong_sha256="93cbb95dae66cdf2dd5da7735ee738d8b1cb736c2877a4516bb8fea010e0f566")
F32_PLAN = "b927c3fb37f90e76c7acbe3e961441bd600021573fe68eef5a8fdea0aee3450f"
F32_PREVIOUS = dict(release_sha256="3cf1a276efb96c67918997396c3fac21d81038128de25ea74bcf8d00c36617a8",
                    strong_sha256="d5da326ba84923a64bd822472f3b8fc3a2c932b9061ae5d52dd7d8ec57e01e73")
TIMING_PLAN = "459d1206ab4cef85dda1d566732810565972a499708cd4e1263bccf467c4511a"
TIMING_PREVIOUS = dict(release_sha256="cb7ded53819e0a55a19fc7e6b4eacb44b6f34310ff0703150f37a5cad41027eb",
                       strong_sha256="6f079097bb24569bc10df9dcea8554ce64f67591b07ab5bfae9e1f5e2060c883")
WAITS_PLAN = "f1f4c8340cb4ad50b59e92d7d5c3537f5beb96a08c82ea14276ea2f54e23ca03"
GENERIC_PLAN = "bc8988a0d2c68723904530dfacce78185d025d5d1c4404002cd330fc165d30ad"
EXCLUSIVE_PLAN = "918e8c0dcf1516991a0da55c18d0fa0b36e00a7f9fd7c2236bfb948ca19c3f20"
EXCLUSIVE_PREVIOUS = dict(release_sha256="b159e2a7ad36c2f0c1c2899e986ee25b7304b9e6b75b2ff37910d73285adf44d",
                          strong_sha256="2893276e43fc9eeadf54b466c76398aa9c235669f5989cf97883572d0b3e5e59")
GENERIC_PREVIOUS = dict(release_sha256="7a077a38ff73101857c507aa901ea37e3dcef70568f21486a68b3de01851df12",
                        strong_sha256="6ea5ed9d76368c3b07ca3cbc69198480dd121d69b76f2a66535623f73a62f497")
WAITS_PREVIOUS = dict(release_sha256="413a4fee2c902f0b91cc68800cecb0b5087255d638ab641972ba7f9ac8b24502",
                      strong_sha256="83df82efe682e894a3af7c6a7446d0221348dc4059a77a43cc5717c24c8c85ef")


def attention_signature(signature, enabled):
    """Verify all 12 layers of a single prompt, preserving the other dispatches."""
    counts = Counter()
    rest = []
    for row in signature:
        short = row[0].split("(")[0].split("::")[-1]
        if short in ("AttentionScalarHeadTriple", "AttentionKernel"):
            counts[short] += 1
        else:
            rest.append(row)
    expected = "AttentionScalarHeadTriple" if enabled else "AttentionKernel"
    check(counts == {expected: 12}, "wrong attention dispatch")
    return sha256(json.dumps(rest, separators=(",", ":")).encode()).hexdigest()


def io_deltas(records, *, users=8):
    """Keep process counters distinct from bytes requested by the row reader."""
    check(users in (1, 8) and len(records) == users, "missing I/O samples")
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


def profile(root, name, chunks, *, full=False, attention=None):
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
            if attention is not None:
                stats["other_dispatch_sha256"] = attention_signature(signature, attention)
            stats["wait_outside_min_ns"] = chunk["wait_ns"]-stats["wait_kernel_max_ns"]
            stats["wait_outside_max_ns"] = chunk["wait_ns"]-stats["wait_kernel_min_ns"]
        seen += len(group)
    check(seen == len(calls), "unassigned kernel")
    if full:
        return stages(calls)


def decode_partition(lines, trial, exclusive=False):
    """Partition an already verified timeline at the last prefill boundary."""
    chunks, batches, _ = timeline(lines, 2048, exclusive)
    cut = chunks[-1]["decodes_before"]
    before = sum(duration for _, duration in batches[:cut])
    after = sum(duration for _, duration in batches[cut:])
    check(0 < cut < len(batches) and before+after == trial["decode_ns"], "decode accounting")
    return dict(widths=[width for width, _ in batches], calls_before=cut,
                before_ns=before, after_ns=after)


def rates(trials, labels, clock, work):
    times = [trials[key][clock] for key in labels]
    check(all(x > 0 for x in times), "missing timing")
    return dict(pooled=work*1e9/mean(times), median=median(work*1e9/t for t in times),
                spread=max(times)/min(times)-1)


def comparison(trials):
    """Frozen screening rule. Compare equal work over summed durations in each order."""
    check(list(trials) == list("abcdefgh"), "missing order")
    for label, trial in trials.items():
        check(trial["automatic_f32"] == (label in "bceh") and not trial["splits"]
              and "stages" not in trial, "wrong timing arm")
        check(trial["per_user"] == trials["a"]["per_user"], "changed proposal ledger")
        for field in ("widths", "calls_before"):
            check(trial["decode_partition"][field] == trials["a"]["decode_partition"][field],
                  "changed dispatch order")
    results = {}
    for order, controls, candidates in (("ABBA", "ad", "bc"), ("BAAB", "fg", "eh")):
        group = {}
        for field, clock, work in (("pp", "prefill_ns", 8*2048), ("tg", "decode_ns", 8*128)):
            a = rates(trials, controls, clock, work)
            b = rates(trials, candidates, clock, work)
            # Compare exact integer clock ratios. A gain equal to spread
            # cannot clear the strict PP gate by a floating-point rounding.
            times = [trials[key][clock] for key in controls]
            gain = Fraction(sum(times), sum(trials[key][clock] for key in candidates))-1
            spread = Fraction(max(times), min(times))-1
            passed = gain > spread if field == "pp" else gain >= -spread
            group[field] = dict(control=a, candidate=b, gain=float(gain), passed=passed)
        results[order] = group
    return dict(orders=results, follow_up=all(m["passed"] for g in results.values() for m in g.values()))


# Bind one review mode to one plan, predecessor and retained build.
F32_BUILD = "c8-f32-build-20261212-r2"
WINDOWS = {
    "ple": (PLAN, PREVIOUS, "serving", "ple-intervals-build-20261212-r2"),
    "io": (IO_PLAN, IO_PREVIOUS, "ple-intervals", "ple-io-build-20261212-r1"),
    "f32": (F32_PLAN, F32_PREVIOUS, "ple-io", F32_BUILD),
    "timing": (TIMING_PLAN, TIMING_PREVIOUS, "c8-f32", F32_BUILD),
    "waits": (WAITS_PLAN, WAITS_PREVIOUS, "c8-f32-timing", "c8-waits-build-20261212-r1"),
    "generic": (GENERIC_PLAN, GENERIC_PREVIOUS, "c8-waits", F32_BUILD),
    "exclusive": (EXCLUSIVE_PLAN, EXCLUSIVE_PREVIOUS, "c8-generic", F32_BUILD),
}


def report(scope, *, window="ple"):
    check(window in WINDOWS, "unknown replay window")
    digest, prior, predecessor, source = WINDOWS[window]
    full = window != "ple"
    f32 = window not in ("ple", "io")
    unprofiled = window in ("timing", "waits", "generic", "exclusive")
    exclusive = window == "exclusive"
    plan, receipt, checked = sealed(scope, digest, prior)
    root = scope/"remote"
    base = scope.with_name("g01-unified-q4-seed-transfer-c8-20261212-r1")
    reference = scope.with_name("g01-unified-q4-prefill-policy-20261212-r1")/"plan.json"
    previous = scope.with_name(f"g01-unified-q4-{predecessor}-20261212-r1")/"remote"
    build = scope.with_name("g01-unified-q4-"+source)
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
    if window in ("timing", "generic", "exclusive"):
        order = "abcdefgh"
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate"]+["q4-short-"+k for k in order], "order")
    trials = {}
    for w in plan["work"][1:]:
        name = w["name"]
        label = name[-1]
        review = checked["results"][name]
        traced = (full and not unprofiled) or label in "pq"
        check(review["profiled"] == traced == ("--kernel-trace" in w["argv"]), "profile mix")
        control = "a" if f32 else {"p": "a", "q": "b"}.get(label, label)
        baseline = old["work"][1+"abcd".index(control)]
        args, env = w["argv"], dict(w["env"])
        attention = None
        if f32:
            attention = window != "generic" and label in "bceh"
            check(env.pop("LIE_DIAG_C8_Q4_F32") == str(int(attention)), "attention arm")
            if unprofiled:
                check(review["automatic_f32"] == attention, "timed selector")
            else:
                check(review["f32_triples"] == 96*int(attention), "profiled selector")
        if traced:
            args = args[args.index("--")+1:]
            check(env.pop("LIE_DIAG_C8_ROCTX").endswith("librocprofiler-sdk-roctx.so"), "ROCtx")
        expected_env = dict(baseline["env"])
        if exclusive:
            expected_env["G01_COHORT_POLICY"] = "cold-exclusive"
        check(env == expected_env and
              [arg.replace(plan["label"], old["label"]).replace(name+".jsonl", baseline["name"]+".jsonl")
               for arg in args] == baseline["argv"], "frontend drift")
        data = case(root, plan, w, ref, review, mtp_build=FIX, exclusive_short=exclusive,
                    split_roles=() if f32 else ("b", "c", "q"))
        lines = (root/(name+".stderr")).read_text().splitlines()
        if f32:
            check([s for s in lines if s.startswith("G01_C8_F32")] ==
                  [f"G01_C8_F32 enabled={int(attention)}"], "selector witness")
            data["automatic_f32"] = attention
            if unprofiled:
                data["decode_partition"] = decode_partition(lines, data, exclusive)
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
            timing = profile(root, name, chunks, full=full, attention=attention)
            if full:
                data["stages"] = timing
        if full:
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
    if f32 and not unprofiled:
        for position in zip(*(trial["chunks"] for trial in trials.values()), strict=True):
            check(len({c["profile"]["other_dispatch_sha256"] for c in position}) == 1,
                  "other dispatches changed")
    result = dict(**receipt, source=FIX, diagnostic=True, promoted=False, trials=trials)
    if window in ("timing", "exclusive"):
        result.update(comparison(trials))
    return result


def table(result):
    """Rebuild the diagnostic and timing tables with distinct denominators."""
    plan = result["plan_sha256"]
    if plan in (TIMING_PLAN, EXCLUSIVE_PLAN):
        lines = ["| Order | Metric | Generic pooled | F32 pooled | Change | Control spread | Pass |",
                 "|---|---|---:|---:|---:|---:|---|"]
        for order, summary in result["orders"].items():
            for metric, item in summary.items():
                a, b = item["control"], item["candidate"]
                precision = 2 if metric == "pp" else 3
                passed = "yes" if item["passed"] else "no"
                lines.append(f'| {order} | {metric.upper()} | {a["pooled"]:.{precision}f} | '
                             f'{b["pooled"]:.{precision}f} | {item["gain"]:+.2%} | {a["spread"]:.2%} | {passed} |')
        return "\n".join(lines)
    check(plan in (F32_PLAN, IO_PLAN), "unsupported table")
    f32 = plan == F32_PLAN
    mode, stage = ("F32 triple", "Selected attention") if f32 else ("Split", "Generic attention")
    lines = [f"| Arm | {mode} | Prefill | Wait | Wait outside kernels ≥ | Kernel union | {stage} | Read MB |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, trial in result["trials"].items():
        triple = trial.get("automatic_f32", False)
        enabled = triple if f32 else bool(trial["splits"])
        kernel = "AttentionScalarHeadTriple" if triple else "AttentionKernel"
        spans = [c["profile"] for c in trial["chunks"]]
        fields = [trial["prefill_ns"], sum(c["wait_ns"] for c in trial["chunks"]),
                  sum(p["wait_outside_min_ns"] for p in spans), sum(p["kernel_union_ns"] for p in spans),
                  trial["stages"][kernel]["total_ns"], trial["process_io_sum"]["read_bytes"]]
        values = " | ".join(f"{n/1e6:.3f}" for n in fields)
        lines.append(f'| {label} | {"on" if enabled else "off"} | {values} |')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--io", dest="window", action="store_const", const="io", help="Replay the eight-range process I/O window")
    mode.add_argument("--c8-f32", dest="window", action="store_const", const="f32", help="Replay the C8 F32 attention diagnostic")
    mode.add_argument("--c8-timing", dest="window", action="store_const", const="timing", help="Replay the unprofiled C8 orders")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.scope.resolve(), window=args.window or "ple")
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 prefill table drift")
    print(json.dumps(result, sort_keys=True, indent=2))
