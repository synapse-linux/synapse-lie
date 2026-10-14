#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Attribute saved GLM 16K prefill Q8 WMMA time by reached grid/tile shape."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


KERNEL = re.compile(r"W8A8BlockedWmmaGEMMKernel<\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*false>")
TRACE_NAMES = ("evidence/trace-a/trace_kernel_trace.csv",
               "evidence/trace-b/trace_kernel_trace.csv")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def analyze_trace(data):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    needed = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
              "Grid_Size_X", "Grid_Size_Y", "Workgroup_Size_X"}
    if not rows or not needed.issubset(rows[0]):
        raise ValueError("Incomplete kernel trace")
    kernels = [r for r in rows if r["Kind"] == "KERNEL_DISPATCH" and
               r["Start_Timestamp"] and r["End_Timestamp"]]
    prefill_markers = sorted(int(r["Start_Timestamp"]) for r in kernels if
                             r["Kernel_Name"].startswith("batch_embeddings("))
    decode_markers = sorted(int(r["Start_Timestamp"]) for r in kernels if
                            r["Kernel_Name"].startswith("embedding_vector("))
    if len(prefill_markers) != 8 or len(decode_markers) != 128 or \
            prefill_markers[-1] >= decode_markers[0]:
        raise ValueError("Expected complete 16K/2048/TG128 phase markers")
    groups = defaultdict(lambda: [0, 0])
    for row in kernels:
        match = KERNEL.search(row["Kernel_Name"])
        start = int(row["Start_Timestamp"])
        if not match or not prefill_markers[0] <= start < decode_markers[0]:
            continue
        end = int(row["End_Timestamp"])
        if end < start or int(row["Workgroup_Size_X"]) != 256:
            raise ValueError("Invalid Q8 dispatch timing/workgroup")
        bm, bn, bk, wm, wn = map(int, match.groups())
        gx, gy = int(row["Grid_Size_X"]), int(row["Grid_Size_Y"])
        if gx != 4096 or gy < 1 or bm not in (64, 128) or bn != 128:
            raise ValueError("Unexpected prefill Q8 grid")
        key = (bm, bn, bk, wm, wn, gx, gy)
        groups[key][0] += 1
        groups[key][1] += end - start
    if sum(value[0] for value in groups.values()) != 2368:
        raise ValueError("Unexpected Q8 prefill dispatch count")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    archive_bytes = args.archive.read_bytes()
    samples = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        for name, tag in zip(TRACE_NAMES, ("a", "b")):
            member = archive.extractfile(name)
            if member is None:
                raise ValueError(f"Missing {name}")
            data = member.read()
            samples[tag] = {"trace_csv_sha256": sha256(data),
                            "groups": analyze_trace(data)}
    if samples["a"]["groups"].keys() != samples["b"]["groups"].keys():
        raise ValueError("Trace shape sets differ")
    shapes = []
    for key in sorted(samples["a"]["groups"],
                      key=lambda k: -sum(samples[t]["groups"][k][1] for t in ("a", "b"))):
        a, b = (samples[tag]["groups"][key] for tag in ("a", "b"))
        if a[0] != b[0]:
            raise ValueError("Trace shape call counts differ")
        bm, bn, bk, wm, wn, gx, gy = key
        shapes.append({"tile": {"BM": bm, "BN": bn, "BK": bk, "WM": wm, "WN": wn},
                       "grid_x_threads_y_blocks": [gx, gy], "inferred_output_rows_from_grid": gy * bm,
                       "input_tokens_per_dispatch_from_grid": gx // 256 * bn,
                       "calls_per_request": a[0],
                       "seconds": {"a": a[1] / 1e9, "b": b[1] / 1e9,
                                   "mean": (a[1] + b[1]) / 2e9}})
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q8-shape-attribution.v1",
              "scope": "Saved selected-composition GLM original-Q2 16K C1 ROCm traces; diagnostic kernel time, not canonical rate or numerical qualification.",
              "archive_sha256": sha256(archive_bytes),
              "trace_csv_sha256": {tag: samples[tag]["trace_csv_sha256"] for tag in ("a", "b")},
              "shape_key_limit": "The trace gives tile and grid, not K or model tensor identity. Any K mapping from dispatch policy is an inference.",
              "q8_i8_mean_seconds": sum(s["seconds"]["mean"] for s in shapes),
              "q8_i8_calls_per_request": sum(s["calls_per_request"] for s in shapes),
              "shapes": shapes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
