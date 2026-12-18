#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile two C8 device traces with the unprofiled fixed-build controls."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import c8_modes
import c8_pairs
from c1_ssm import name, duration
from report import check, read, sha

PLAN = "227baac580b259a1c52c1cc75b3ecf19039bcf33aba71da2a0e4b91aaebaba9e"
RUN = "g01-c8-q2-dispatch-20261216-r1"
PREVIOUS = dict(strong_sha256="8159050d67a0a83ecb343a11f807ce448fb1a9d33250d5cf9d5ea2e0a12a8394",
                release_sha256="88f6ea628879da7582da20b0a85d3db06f3e1b48dad9f5cafd2b7197859ae6dd")
PANEL = "GdnPrefillFull2048Panel16Kernel"
PROJECTION = "DenseF16GdnPanel16InputKernel"
FUSED = "GdnPrefillFusedHalfKernel"
DENSE = "DenseF16GEMMKernel"
RESUME = "HcMoeHalfResidualResume"
FENCE = "HcMoeHalfIssueFenceKernel"
RESTORE = "RestoreGdnStateKernel"
DOWN = "HcDownFixedSurfaceKernel"
DEFER = "HcMixDeferredPanelKernel"
PRODUCERS = {"HcQ4ResidualProducer": "HcQ4ResidualPanelMix",
             "HcQ8NormViewRegisterEvenProducer": "HcQ8NormViewPanelMix"}


def controls(source, plan):
    def relocate(value):
        return json.loads(json.dumps(value).replace("/"+source["label"]+"/", "/"+plan["label"]+"/"))
    for key in ("model_assets", "tokens_sha256", "device", "boot_id", "proof", "expected",
                "storage", "cpu_limit_mc", "assets", "minimum_available_memory_bytes"):
        check(relocate(source[key]) == plan[key], "changed "+key)
    steps = {step["name"]: relocate(step) for step in source["work"]}
    work = [steps["preflight-bench"]]
    for mode in ("ar", "mtp"):
        step = steps["q2-"+mode+"-a-bench"]
        step["argv"] = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "--output-format", "csv",
                        "--output-file", step["name"], "--output-directory",
                        str(Path(step["argv"][0]).parent), "--"] + step["argv"]
        work.append(step)
    check(plan["work"] == work, "profile differs from untraced control")


def launches(path):
    # A full TG128 trace can have hundreds of thousands of dispatches.
    # Keep compact records and sort by dispatch ID to tolerate CSV flush order.
    result = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            leaf = name(row)
            result.append((int(row["Dispatch_Id"]), leaf, int(row["Grid_Size_X"]),
                           duration(row), int(row["Start_Timestamp"]), row["Stream_Id"]))
    result.sort()
    return result


def chain(block, start, leaves):
    check(start >= 0, "missing producer")
    rows = block[start:start+len(leaves)]
    check([r[1] for r in rows] == leaves, "unexpected adjacent dispatch")
    check(all(a[5] == b[5] and a[4]+a[3] <= b[4] for a, b in zip(rows, rows[1:])),
          "unexpected stream or overlapping times")
    return [r[3] for r in rows]


def costs(block):
    """Match immediate projections only. A generic GEMM occurs in other layers."""
    counts = Counter(r[1] for r in block)
    panel = counts[PANEL] == 36
    resume = counts[RESUME] == 46
    check(counts[PANEL]+counts[FUSED] == 36 and counts[PROJECTION] == counts[PANEL]
          and counts[PANEL] in (0, 36), "missing or mixed recurrence")
    check(counts[RESUME]+counts[FENCE] == 46 and counts[RESUME] in (0, 46)
          and counts[RESTORE] == 0, "missing or mixed residual")
    check(counts[DOWN] == 96 and counts[DEFER] == 46
          and sum(counts[k] for k in PRODUCERS) == 48
          and counts["HcQ4ResidualProducer"] == counts[RESUME], "incomplete HC chain")
    ns = Counter()
    for i, (_, leaf, *_) in enumerate(block):
        if leaf in (PANEL, FUSED):
            a, b = chain(block, i, [leaf, PROJECTION if panel else DENSE])
            ns["recurrence"] += a
            ns["projection"] += b
        if leaf in (RESUME, FENCE):
            _, a, b, c = chain(block, i-1, ["RoutedQ2HalfStorageKernel", leaf, DOWN, DEFER])
            ns["residual"] += a+b+c
        if leaf in PRODUCERS:
            ns["producer"] += sum(chain(block, i, [leaf, DOWN, PRODUCERS[leaf]]))
    return dict(panel=panel, resume=resume, deferred=counts["HcQ4ResidualProducer"], ns=dict(ns))


def analyze(rows, witness, rejected):
    check(len(rows) == witness["total"] and all(r[0] == i and r[3] > 0
          for i, r in enumerate(rows, 1)), "incomplete trace or invalid duration")
    # The independent counter stops at the first '(' in a demangled symbol.
    # Parse anonymous namespaces as well to include templated projections.
    counts = Counter(r[1] for r in rows)
    check(all(counts[k] == v for k, v in witness["counts"].items()), "device count disagreement")
    starts = [i for i, r in enumerate(rows) if r[1] == "EmbedKernel"]
    blocks = []
    for begin, end in zip(starts, starts[1:]):
        if rows[begin][2] == 2048*256:
            blocks.append(costs(rows[begin:end]))
    check(len(blocks) == witness["chunks"] == 32 and starts and rows[starts[-1]][2] != 2048*256,
          "incomplete prompt boundaries")
    for field in ("panel", "resume", "deferred"):
        check(len({b[field] for b in blocks}) == 1, "different routes across chunks")
    check(counts[PANEL]+counts[FUSED] == 32*36 and counts[RESUME]+counts[FENCE] == 32*46,
          "misplaced prefill kernels")
    check(counts[RESTORE] == rejected*36 and all(r[2] == 786432 for r in rows if r[1] == RESTORE),
          "unexpected rollback count or size")
    return dict(dispatches=len(rows), chunks=len(blocks), panel=counts[PANEL],
                fused=counts[FUSED], projection=counts[PROJECTION], resume=counts[RESUME],
                fence=counts[FENCE], restores=counts[RESTORE], rejected=rejected,
                restore_ns=sum(r[3] for r in rows if r[1] == RESTORE),
                ns={k: sum(b["ns"][k] for b in blocks) for k in blocks[0]["ns"]},
                blocks=blocks)


def report(evidence):
    scope = evidence/RUN
    plan, review, record = c8_pairs.release(scope, PLAN, PREVIOUS)
    control = evidence/c8_modes.RUN/"remote"
    check(sha(control/"plan.json") == c8_modes.PLAN, "wrong control")
    controls(read(control/"plan.json"), plan)
    baseline = c8_modes.report(evidence)
    results = verified_traces(scope, plan, review, control, baseline, ("ar", "mtp"))
    return dict(window=record, binary=baseline["binary"], build=baseline["build"],
                corpus=baseline["corpus"], profiling_only=True, results=results)


def verified_traces(scope, plan, review, control, baseline, labels):
    """Match each trace by its full trial name, including same-mode comparisons."""
    remote = scope/"remote"
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and review["matched_rows"] == 16 and review["exact"] and review["exact_drafts"]
          and review["profiling_only"], "review mismatch")
    results = {}
    for label, step in zip(labels, plan["work"][1:], strict=True):
        key = step["name"]
        mode = key.split("-")[1]
        stored, = [v for v in review["trials"]["q2-"+mode+"-bench"] if v["name"] == key]
        def log(path):
            return [json.loads(row) for row in (path/(key+".jsonl")).read_bytes().splitlines()]
        equal, drafts, jobs = c8_pairs.compare_rows(log(remote), log(control))
        expected, = [t for t in baseline["trials"] if t["name"] == key]
        check(equal == drafts == 8 and
              [c8_pairs.id_hash(j["output_ids"]) for j in jobs] == expected["outputs"] == stored["outputs"]
              and stored["dispatch"] == expected["scalar_attention"], "changed output or prompt")
        peak = read(remote/(key+"-exit.json"))["peak_cpu_mc"]
        check(0 < peak <= 100000, "CPU condition")
        path = remote/(key+"_kernel_trace.csv")
        witness = review["traces"][key]
        check(sha(path) == witness["sha256"], "wrong kernel trace")
        results[label] = dict(peak_cpu_mc=peak, trace_sha256=witness["sha256"],
                              matched_rows=equal, matching_counts=drafts, outputs=stored["outputs"],
                              **analyze(launches(path), witness, stored["drafted"]-stored["accepted"]))
    return results


def table(data):
    lines = ["| Mode | Panel16 / fused | Resume / fence | GDN + projection (ms) | HC groups (ms) | Restores | Restore (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("ar", "mtp"):
        values = data["results"][mode]
        ns = values["ns"]
        lines.append(f"| {mode.upper()} | {values['panel']} / {values['fused']} | "
                     f"{values['resume']} / {values['fence']} | "
                     f"{(ns['recurrence']+ns['projection'])/1e6:.2f} | "
                     f"{(ns['residual']+ns['producer'])/1e6:.2f} | "
                     f"{values['restores']} | {values['restore_ns']/1e6:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "C8 dispatch table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
