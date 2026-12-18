#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Attribute the GDN chain within existing Q2/Q4 traces. No throughput inference."""
import argparse
import csv
import json
from pathlib import Path

import c1_scatter
import c1_ssm_model
import c1_ssm_walk
from c1_ssm import name, duration
from c1_ssm_walk_trace import blocks
from report import check, read, sha

SPLIT = ["GdnPrepKqKernel", "GdnPrepAbKernel", "GdnRowSplitKernel", "GdnEpilogueKernel",
         "DenseF16GEMMKernel"]
PANEL = ["GdnPrefillFull2048Panel16Kernel", "DenseF16GdnPanel16InputKernel"]


def measure(rows, panel):
    """Include just the recurrent update and the adjacent output projection."""
    chain = PANEL if panel else SPLIT
    names = [name(r) for r in rows]
    starts = [i for i, leaf in enumerate(names) if leaf == chain[0]]
    # A dense GEMM can also belong to a different layer. All GDN-specific
    # dispatches, including the dedicated Panel16 projection, must be accounted for.
    recurrent = [leaf for leaf in chain if "Gdn" in leaf]
    check([leaf for leaf in names if "Gdn" in leaf] == recurrent * 36,
          "unexpected GDN count or mixed route")
    ns = dict.fromkeys(chain, 0)
    for i in starts:
        check(names[i:i+len(chain)] == chain, "missing or reordered GDN operation")
        for j, leaf in enumerate(chain):
            elapsed = duration(rows[i+j])
            check(elapsed > 0, "invalid GDN time")
            ns[leaf] += elapsed
    return dict(blocks=len(starts), calls=len(starts)*len(chain), device_ns=sum(ns.values()),
                by_symbol_ns=ns)


def report(evidence):
    original = evidence/"g01-unified-c1-scatter-native-20261212-r1"
    packed = evidence/"g01-unified-ssm-q2-native-20261213-r2"
    release = evidence/"g01-unified-ssm-walk8k-20261213-r1"
    c1_scatter.report(original)
    c1_ssm_model.report(packed)
    c1_ssm_walk.report(evidence)
    data = {}
    for case, root, model, arm, n, panel in (
            ("native-q2", original, "q2", "default", 1, False),
            ("native-q4", original, "q4", "default", 1, True),
            ("packed-q2", packed, "q2", "default", 1, False),
            ("release-q2", release, "q2", "joint", 4, True)):
        plan = read(root/"plan.json")
        for mode in ("ar", "mtp"):
            key = f"trace-{model}-{mode}-{arm}"
            step, = (w for w in plan["work"] if w["name"] == key)
            env = step["env"]
            check((not env if n == 1 else env["LIE_QWEN_GDN_PREFILL_FUSED"] == "1"), "profile drift")
            trace = root/"remote"/(key+"_kernel_trace.csv")
            with trace.open(newline="") as stream:
                raw = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
            rows, span = list(blocks(raw, n))[0]
            data[case+"-"+mode] = dict(**measure(rows, panel), span_ns=span,
                                       trace_sha256=sha(trace), plan_sha256=sha(root/"plan.json"),
                                       source=plan["assets"]["bench"]["identity"]["build_id"])
    return data


def table(data):
    for k, r in data.items():
        yield (f"| GDN {k} | "+r["source"][:9]+f" | {r['calls']} | {r['device_ns']/1e6:.2f} | "
               f"{r['span_ns']/1e6:.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
