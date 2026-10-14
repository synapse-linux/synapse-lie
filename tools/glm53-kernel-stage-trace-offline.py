#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline robust parser for saved GLM ROCm kernel traces without inference.

GPU kernel time is diagnostic. It is not the uninstrumented PP/TG timer and
its idle gaps are not automatically CPU or reactive-scheduler overhead.
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "tools/analyze-glm53-runtime-trace.py"
SPEC = importlib.util.spec_from_file_location("glm53_runtime_categories", CLASSIFIER)
RUNTIME = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNTIME)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def kernel_rows(path):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("Missing ROCm kernel-trace columns")
        for row in rows:
            if row["Kind"] != "KERNEL_DISPATCH":
                continue
            if not row.get("Start_Timestamp") or not row.get("End_Timestamp"):
                continue
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if start < 0 or end < start:
                raise ValueError("Invalid ROCm kernel timestamps")
            yield row["Kernel_Name"], start, end


def union_ns(intervals):
    if not intervals:
        return 0
    intervals.sort()
    start, end = intervals[0]
    total = 0
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def analyze(trace, prompt_tokens, output_tokens=128):
    if prompt_tokens < 2048 or prompt_tokens % 2048 or output_tokens != 128:
        raise ValueError("Expected complete 2K/TG128 GLM workload")
    chunks = prompt_tokens // 2048
    batch = sorted(start for name, start, _ in kernel_rows(trace)
                   if name.startswith("batch_embeddings("))
    decode = sorted(start for name, start, _ in kernel_rows(trace)
                    if name.startswith("embedding_vector("))
    if len(batch) != chunks or len(decode) != output_tokens or batch[-1] >= decode[0]:
        raise ValueError("Incomplete GLM prefill/decode trace boundaries")
    if len(set(batch)) != chunks or len(set(decode)) != output_tokens:
        raise ValueError("Duplicate GLM phase marker timestamps")
    prefill_start, decode_start = batch[0], decode[0]
    phases = {name: {"calls": 0, "kernel_sum_ns": 0, "stages": defaultdict(
        lambda: {"calls": 0, "duration_ns": 0}), "intervals": [],
        "kernel_names": defaultdict(lambda: {"calls": 0, "duration_ns": 0})}
        for name in ("setup", "prefill", "decode")}
    by_chunk = [defaultdict(int) for _ in batch]
    first_start = None
    last_end = 0
    for name, start, end in kernel_rows(trace):
        first_start = start if first_start is None else min(first_start, start)
        last_end = max(last_end, end)
        phase = "setup" if start < prefill_start else "prefill" if start < decode_start else "decode"
        entry = phases[phase]
        duration = end - start
        stage = RUNTIME.category(name)
        entry["calls"] += 1
        entry["kernel_sum_ns"] += duration
        entry["stages"][stage]["calls"] += 1
        entry["stages"][stage]["duration_ns"] += duration
        entry["kernel_names"][name]["calls"] += 1
        entry["kernel_names"][name]["duration_ns"] += duration
        entry["intervals"].append((start, end))
        if phase == "prefill":
            chunk = bisect_right(batch, start) - 1
            if not 0 <= chunk < chunks:
                raise ValueError("Prefill kernel outside chunk markers")
            by_chunk[chunk][stage] += duration
    if first_start is None:
        raise ValueError("Empty ROCm kernel trace")
    boundaries = {"setup": (first_start, prefill_start),
                  "prefill": (prefill_start, decode_start),
                  "decode": (decode_start, last_end)}
    report = {}
    for phase, entry in phases.items():
        begin, end = boundaries[phase]
        intervals = [(max(start, begin), min(stop, end)) for start, stop in entry["intervals"]
                     if start < end and stop > begin]
        active = union_ns(intervals)
        span = end - begin
        if active > span:
            raise ValueError("GPU busy time exceeds phase span")
        total = entry["kernel_sum_ns"]
        report[phase] = {"calls": entry["calls"], "kernel_sum_ns": total,
                         "busy_union_ns": active, "span_ns": span,
                         "gap_ns": span - active,
                         "stages": [{"name": name, **value,
                                     "kernel_sum_percent": 100 * value["duration_ns"] / total if total else 0}
                                    for name, value in sorted(entry["stages"].items(),
                                                              key=lambda item: -item[1]["duration_ns"])],
                         "kernels": [{"name": name, **value}
                                     for name, value in sorted(entry["kernel_names"].items(),
                                                               key=lambda item: -item[1]["duration_ns"])]}
    return {"schema": "synapse-lie.glm53-kernel-stage-trace.v1",
            "SPDX-License-Identifier": "MIT",
            "scope": "One profiled C1 original-model GLM kernel trace; diagnostic attribution, not canonical PP/TG or quality proof",
            "trace_sha256": sha256(trace),
            "reader_sha256": sha256(Path(__file__)),
            "classifier_sha256": sha256(CLASSIFIER),
            "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
            "prefill_chunks": chunks,
            "phase_boundary_ns": {"prefill_start": prefill_start,
                                  "decode_start": decode_start},
            "phases": report,
            "by_prefill_chunk": [{"prompt_depth_tokens": (i + 1) * 2048,
                                  "stage_kernel_sum_ns": dict(stages)}
                                 for i, stages in enumerate(by_chunk)],
            "limitations": ["Profiler callbacks alter runtime; use the separately saved unprofiled job for PP/TG.",
                            "Kernel sums can exceed wall time when GPU streams overlap; gap is not solely CPU scheduling.",
                            "Kernel names and counts identify paths, not model quality or original-weight numerical agreement."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile-review", type=Path, required=True)
    parser.add_argument("--control-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile_review.read_text())
    control = json.loads(args.control_review.read_text())
    if (profile.get("schema") != "synapse-lie.glm53-core-rate-review.v1" or
            control.get("schema") != profile["schema"] or
            profile.get("prompt_tokens") != control.get("prompt_tokens") or
            profile.get("context_capacity") != control.get("context_capacity") or
            profile.get("input_ids_sha256") != control.get("input_ids_sha256") or
            profile.get("output_ids_sha256") != control.get("output_ids_sha256") or
            profile.get("output_tokens") != control.get("output_tokens") or
            profile.get("output_tokens") != 128):
        raise ValueError("Profile and canonical C1 physical input/output differ")
    result = analyze(args.trace, profile["prompt_tokens"], profile["output_tokens"])
    result["profile_review_sha256"] = sha256(args.profile_review)
    result["control_review_sha256"] = sha256(args.control_review)
    result["same_input_and_output_ids"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
