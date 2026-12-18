#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recover the actual adjacent HC/SSM launches and their inclusive device cost."""
import csv
import json
from pathlib import Path
import sys

from c1_scatter import ORDERS, PLAN
from report import check, read, sha

FIXED = "DenseF16SsmGrid4FixedKernel"
VECTOR = "DenseF16SsmGrid4VectorWindowKernel"
BOUNDARY = "SsmConvBoundaryKernel"
ALPHA = "DenseF16AlphaBetaPackedOnlyKernel"
DENSE = "DenseF16GEMMKernel"
RESUME = {"q2-ar": "HcMoeHalfResidualResume", "q2-mtp": "HcMoeHalfIssueFenceKernel",
          "q4-ar": "Q4DimensionOwnerNextInject", "q4-mtp": "Q4DimensionOwnerNextInject"}
STAGES = ("mix", "grid4", "boundary", "alpha_beta")


def name(row):
    symbol = row["Kernel_Name"].replace("(anonymous namespace)::", "")
    return symbol.split("(", 1)[0].split("<", 1)[0].rsplit("::", 1)[-1].split()[-1]


def geometry(row):
    return tuple(int(row[field + "_" + axis]) for field in ("Grid_Size", "Workgroup_Size")
                 for axis in "XYZ")


def duration(row):
    return int(row["End_Timestamp"]) - int(row["Start_Timestamp"])


def chains(rows, label, packed):
    """Match the first two fixed groups separately from the 34 deferred producers."""
    ns = [name(r) for r in rows]
    indices = [i for i, leaf in enumerate(ns) if leaf.startswith("DenseF16SsmGrid4")]
    check(len(indices) == 36 and indices[0] >= 3, "missing Grid4")
    totals = {k: dict.fromkeys(STAGES, 0) for k in ("first_two", "deferred")}
    if label.startswith("q4"):
        check(packed, "Q4 reference must have packed SSM")
        mixer = "HcNormViewWithSsmPanel"
    else:
        mixer = "HcMixDeferredSsmPanelKernel" if packed else "HcMixDeferredPanelKernel"
    for j, i in enumerate(indices):
        prefix = ["HcDownFixedSurfaceKernel", DENSE, "HcMixEpilogueVec4Kernel"] if j < 2 else [
            RESUME[label], "HcDownFixedSurfaceKernel", mixer]
        use_panel = packed and j >= 2
        expected = prefix + [VECTOR if use_panel else FIXED, BOUNDARY,
                             ALPHA if use_panel else DENSE, "HistoryShiftKernel"]
        check(ns[i-3:i+4] == expected, f"unexpected producer or reader at SSM {j} in {label}")
        if j >= 2:
            check(geometry(rows[i-1]) == (8192, 40, 1, 512, 1, 1), "HC geometry")
        check(geometry(rows[i]) == (4096, 64, 1, 256, 1, 1)
              and geometry(rows[i+1]) == (10240, 64, 3, 256, 1, 1)
              and geometry(rows[i+2]) == (8192, 2, 1, 256, 1, 1), "SSM geometry")
        if not use_panel:
            check("DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true" in
                  rows[i+2]["Kernel_Name"], "unexpected ordinary alpha/beta")
        group = totals["first_two" if j < 2 else "deferred"]
        for stage, r in zip(STAGES, rows[i-1:i+3], strict=True):
            group[stage] += duration(r)
    for group in totals.values():
        group["sum"] = sum(group.values())
    return totals


def profile(path, label, packed):
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    start, = (i for i, r in enumerate(rows) if name(r) == "EmbedKernel"
              and int(r["Grid_Size_X"]) == 2048 * 256)
    stop = next(i for i, r in enumerate(rows) if i > start and name(r) == "EmbedKernel"
                and int(r["Grid_Size_X"]) == 256)
    region = rows[start:stop+1]
    check(len({(r["Agent_Id"], r["Queue_Id"], r["Stream_Id"]) for r in region}) == 1
          and all(int(a["Dispatch_Id"]) < int(b["Dispatch_Id"]) and duration(a) > 0
                  and int(a["End_Timestamp"]) <= int(b["Start_Timestamp"])
                  for a, b in zip(region, region[1:])), "ambiguous dispatch order")
    totals = chains(region[:-1], label, packed)
    span = int(region[-1]["Start_Timestamp"]) - int(region[0]["Start_Timestamp"])
    totals.update(span=span, other_device=sum(map(duration, region[:-1])) -
                  totals["first_two"]["sum"] - totals["deferred"]["sum"],
                  gaps=span-sum(map(duration, region[:-1])))
    check(totals["other_device"] > 0 and totals["gaps"] >= 0, "time conservation")
    return dict(trace_sha256=sha(path), prefill_dispatches=len(region)-1, ns=totals)


def baseline(root):
    remote = root / "remote"
    check(sha(remote / "plan.json") == PLAN, "wrong historical window")
    review = read(remote / "review.stdout")
    check(review["plan_sha256"] == PLAN and review["qualified"], "invalid baseline review")
    cases = {}
    for key in ORDERS:
        report = profile(remote / f"trace-{key}-default_kernel_trace.csv", key, key.startswith("q4"))
        check(review["workloads"][key]["arms"]["default"]["trace_sha256"] == report["trace_sha256"],
              "trace identity")
        cases[key] = report
    return dict(plan_sha256=PLAN, cases=cases)


if __name__ == "__main__":
    print(json.dumps(baseline(Path(sys.argv[1])), indent=2, sort_keys=True))
