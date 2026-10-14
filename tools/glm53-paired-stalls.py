#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare saved same-binary GLM ROCm traces without changing their rates."""

import argparse
import csv
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path


META = (
    "Kernel_Name", "Queue_Id", "Stream_Id", "LDS_Block_Size", "Scratch_Size",
    "VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y",
    "Workgroup_Size_Z", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z",
)
THRESHOLD_NS = {"prefill": 500_000_000, "decode": 10_000_000}
CATEGORY_SOURCE = Path(__file__).with_name("analyze-glm53-runtime-trace.py")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_arm(profile_path, trace_path):
    profile = json.loads(profile_path.read_text())
    trace_sha = sha256(trace_path)
    if profile["input_hashes"].get(trace_path.name) != trace_sha:
        raise ValueError(f"Saved attribution does not pin {trace_path.name}")
    boundary = profile["phase_boundary"]
    rows = {"prefill": {}, "decode": {}}
    with trace_path.open(newline="") as source:
        for row in csv.DictReader(source):
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if start < boundary["prefill_start_ns"]:
                continue
            phase = "prefill" if start < boundary["decode_start_ns"] else "decode"
            dispatch = int(row["Dispatch_Id"])
            if dispatch in rows[phase] or end < start:
                raise ValueError(f"Duplicate dispatch or negative duration: {dispatch}")
            rows[phase][dispatch] = {
                "metadata": tuple(row[key] for key in META),
                "start_ns": start, "end_ns": end,
                "correlation_id": row["Correlation_Id"],
            }
    for phase in rows:
        measured = profile["phases"][phase]
        actual = rows[phase]
        if len(actual) != measured["calls"] or sum(
                r["end_ns"] - r["start_ns"] for r in actual.values()
        ) != measured["kernel_sum_ns"]:
            raise ValueError(f"{phase} trace disagrees with its saved attribution")
    return {"profile": profile, "rows": rows, "trace_path": trace_path,
            "sha256": {str(profile_path): sha256(profile_path),
                       str(trace_path): trace_sha}}


def gap_context(arm, phase, gap):
    stem = str(arm["trace_path"])
    if not stem.endswith("_kernel_trace.csv"):
        raise ValueError("Expected ROCm kernel-trace filename")
    stem = stem[:-len("kernel_trace.csv")]
    a, b = gap["start_ns"], gap["end_ns"]
    after_corr = arm["rows"][phase][gap["after_dispatch_id"]]["correlation_id"]
    result = {"input_sha256": {}, "api_overlap_functions": {},
              "longest_overlapping_api": None, "after_kernel_launch_api": None,
              "memory_copy_overlaps": 0, "memory_allocation_overlaps": 0}
    for suffix, key in (("hip_api_trace.csv", "api"),
                        ("memory_copy_trace.csv", "memory_copy"),
                        ("memory_allocation_trace.csv", "memory_allocation")):
        path = Path(stem + suffix)
        digest = sha256(path)
        if arm["profile"]["input_hashes"].get(path.name) != digest:
            raise ValueError(f"Saved attribution does not pin {path.name}")
        result["input_sha256"][str(path)] = digest
        functions = Counter()
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                if key == "api" and row["Correlation_Id"] == after_corr:
                    result["after_kernel_launch_api"] = {
                        "function": row["Function"], "start_ns": start,
                        "end_ns": end, "correlation_id": after_corr}
                if start >= b or end <= a:
                    continue
                if key == "api":
                    functions[row["Function"]] += 1
                    longest = result["longest_overlapping_api"]
                    if longest is None or end - start > longest["duration_ns"]:
                        result["longest_overlapping_api"] = {
                            "function": row["Function"], "start_ns": start,
                            "end_ns": end, "duration_ns": end - start,
                            "correlation_id": row["Correlation_Id"]}
                else:
                    result[key + "_overlaps"] += 1
        if key == "api":
            result["api_overlap_functions"] = dict(sorted(functions.items()))
    return result


def summarize(arm, phase):
    rows = arm["rows"][phase]
    threshold = THRESHOLD_NS[phase]
    long = []
    for dispatch, row in rows.items():
        duration = row["end_ns"] - row["start_ns"]
        if duration > threshold:
            long.append({"dispatch_id": dispatch, "duration_ns": duration,
                         "kernel": row["metadata"][0],
                         "grid_x": int(row["metadata"][10]),
                         "workgroup_x": int(row["metadata"][7])})
    long.sort(key=lambda row: (-row["duration_ns"], row["dispatch_id"]))
    intervals = sorted((r["start_ns"], r["end_ns"], dispatch)
                       for dispatch, r in rows.items())
    maximum_gap = (0, None, None, None, None)
    last_end, last_dispatch = intervals[0][1], intervals[0][2]
    for start, end, dispatch in intervals[1:]:
        if start > last_end and start - last_end > maximum_gap[0]:
            maximum_gap = (start - last_end, last_end, start,
                           last_dispatch, dispatch)
        if end > last_end:
            last_end, last_dispatch = end, dispatch
    measured = arm["profile"]["phases"][phase]
    long_sum = sum(row["duration_ns"] for row in long)
    gap = dict(zip(("duration_ns", "start_ns", "end_ns",
                    "before_dispatch_id", "after_dispatch_id"), maximum_gap))
    return {
        "dispatches": len(rows), "kernel_sum_ns": measured["kernel_sum_ns"],
        "gpu_gap_ns": measured["gap_ns"],
        "executor_ns": arm["profile"]["profiled_job"][f"{phase}_ns"],
        "threshold_ns": threshold, "long_count": len(long),
        "long_sum_ns": long_sum,
        "other_kernel_sum_ns": measured["kernel_sum_ns"] - long_sum,
        "long_dispatches": long,
        "maximum_gpu_gap": gap,
        "maximum_gpu_gap_context": gap_context(arm, phase, gap),
    }


def compare(left, right):
    a_profile, b_profile = left["profile"], right["profile"]
    if a_profile["matched_contract"] != b_profile["matched_contract"]:
        raise ValueError("Bench contracts differ")
    if not (a_profile["unchanged_output_128_IDs"] and
            b_profile["unchanged_output_128_IDs"]):
        raise ValueError("Saved output-ID qualifications are missing")
    for key in ("prompt_tokens", "output_tokens", "prefill_calls", "decode_calls"):
        if a_profile["profiled_job"][key] != b_profile["profiled_job"][key]:
            raise ValueError(f"Saved jobs differ at {key}")
    result = {"schema": "synapse-lie.glm53-paired-stalls.v1",
              "scope": "Saved .155 original-GGUF 16K/TG128 same-binary traces only; no new GPU run or adjusted PP/TG.",
              "matched_contract": a_profile["matched_contract"],
              "recorded_output_ids_match_control": True,
              "input_sha256": {"left": left["sha256"], "right": right["sha256"]},
              "phases": {}}
    for phase in ("prefill", "decode"):
        a, b = left["rows"][phase], right["rows"][phase]
        if a.keys() != b.keys():
            raise ValueError(f"{phase} dispatch ID sets differ")
        differences = [dispatch for dispatch in a
                       if a[dispatch]["metadata"] != b[dispatch]["metadata"]]
        if differences:
            raise ValueError(f"{phase} GPU geometry differs at {differences[:5]}")
        x, y = summarize(left, phase), summarize(right, phase)
        kernel_delta = x["kernel_sum_ns"] - y["kernel_sum_ns"]
        long_delta = x["long_sum_ns"] - y["long_sum_ns"]
        result["phases"][phase] = {
            "same_dispatch_ids_and_metadata": True, "left": x, "right": y,
            "left_minus_right": {
                "executor_ns": x["executor_ns"] - y["executor_ns"],
                "kernel_sum_ns": kernel_delta,
                "long_sum_ns": long_delta,
                "other_kernel_sum_ns": x["other_kernel_sum_ns"] - y["other_kernel_sum_ns"],
                "gpu_gap_ns": x["gpu_gap_ns"] - y["gpu_gap_ns"],
                "fraction_kernel_delta_from_long_dispatches":
                    long_delta / kernel_delta if kernel_delta else None,
            },
        }
    return result


def compare_families(left, right):
    category = runpy.run_path(str(CATEGORY_SOURCE))["category"]
    result = {
        "schema": "synapse-lie.glm53-paired-stall-families.v1",
        "scope": "Diagnostic per-family partitions of two saved same-binary .155 traces; original PP/TG unchanged.",
        "classifier_sha256": sha256(CATEGORY_SOURCE),
        "input_sha256": {"left": left["sha256"], "right": right["sha256"]},
        "phases": {},
    }
    for phase in ("prefill", "decode"):
        by_arm = []
        for arm in (left, right):
            families = {}
            for row in arm["rows"][phase].values():
                name = category(row["metadata"][0])
                record = families.setdefault(name, {"calls": 0, "kernel_sum_ns": 0,
                                                    "long_calls": 0, "long_sum_ns": 0})
                duration = row["end_ns"] - row["start_ns"]
                record["calls"] += 1
                record["kernel_sum_ns"] += duration
                if duration > THRESHOLD_NS[phase]:
                    record["long_calls"] += 1
                    record["long_sum_ns"] += duration
            expected = {s["name"]: (s["calls"], s["duration_ns"])
                        for s in arm["profile"]["phases"][phase]["stages"]}
            actual = {name: (v["calls"], v["kernel_sum_ns"])
                      for name, v in families.items()}
            if actual != expected:
                raise ValueError(f"{phase} family attribution differs from saved profile")
            for record in families.values():
                record["below_threshold_sum_ns"] = (
                    record["kernel_sum_ns"] - record["long_sum_ns"])
            by_arm.append(families)
        a, b = by_arm
        if a.keys() != b.keys() or any(a[name]["calls"] != b[name]["calls"] for name in a):
            raise ValueError(f"{phase} family call counts differ between runs")
        result["phases"][phase] = {
            "long_threshold_ns": THRESHOLD_NS[phase],
            "families": {
                name: {"left": a[name], "right": b[name],
                       "below_threshold_left_minus_right_ns":
                           a[name]["below_threshold_sum_ns"] -
                           b[name]["below_threshold_sum_ns"]}
                for name in sorted(a, key=lambda key: -b[key]["below_threshold_sum_ns"])
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left-profile", "left-trace", "right-profile", "right-trace", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--family-output", type=Path)
    args = parser.parse_args()
    left = load_arm(args.left_profile, args.left_trace)
    right = load_arm(args.right_profile, args.right_trace)
    result = compare(left, right)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.family_output:
        args.family_output.write_text(json.dumps(compare_families(left, right),
                                                indent=2) + "\n")


if __name__ == "__main__":
    main()
