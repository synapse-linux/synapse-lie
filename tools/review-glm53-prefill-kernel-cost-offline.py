#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline replay of the GLM profiler artifacts using corrected CSV selection."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import argparse


ROOT = Path(__file__).resolve().parents[1]
READER_PATH = ROOT / "tools/glm53-kernel-stage-trace-offline.py"
SPEC = importlib.util.spec_from_file_location("glm53_kernel_stage_trace", READER_PATH)
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_job(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    jobs = [row for row in rows if row.get("event") == "job"]
    if len(jobs) != 1:
        raise ValueError(f"Expected one job in {path}, got {len(jobs)}")
    row = jobs[0]
    required = {
        "prompt_tokens": 16384,
        "prefill_tokens": 16384,
        "output_tokens": 128,
        "prefill_calls": 8,
        "decode_calls": 128,
        "cached_tokens": 0,
        "mtp_drafted_tokens": 0,
    }
    for key, value in required.items():
        if row.get(key) != value:
            raise ValueError(f"{path}: {key}={row.get(key)!r}, expected {value!r}")
    ids = row.get("output_ids")
    if not isinstance(ids, list) or len(ids) != 128:
        raise ValueError(f"{path}: malformed output_ids")
    return row, hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def trace_csv(directory):
    required = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"}
    candidates = []
    for path in directory.rglob("*.csv"):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                continue
            rows = list(reader)
        kernels = [row for row in rows if row.get("Kind") == "KERNEL_DISPATCH"]
        if kernels:
            candidates.append((path, len(kernels)))
    if len(candidates) != 1:
        raise ValueError(f"Expected one kernel CSV in {directory}, got {candidates}")
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence_root
    samples = {}
    for tag in ("profile-a", "profile-b"):
        job, ids_sha = one_job(evidence / f"{tag}.jsonl")
        csv_path, kernel_calls = trace_csv(evidence / f"trace-{tag[-1]}")
        attribution = READER.analyze(csv_path, 16384, 128)
        prefill = attribution["phases"]["prefill"]
        decode = attribution["phases"]["decode"]
        samples[tag] = {
            "bench_jsonl_sha256": sha(evidence / f"{tag}.jsonl"),
            "output_ids_sha256_diagnostic_only": ids_sha,
            "trace_csv": str(csv_path.resolve().relative_to(ROOT)),
            "trace_csv_sha256": sha(csv_path),
            "kernel_dispatches": kernel_calls,
            "kernel_dispatch_rows_without_timestamps": sum(
                1 for row in csv.DictReader((evidence / f"trace-{tag[-1]}" / "trace_kernel_trace.csv").open(newline=""))
                if row.get("Kind") == "KERNEL_DISPATCH" and
                (not row.get("Start_Timestamp") or not row.get("End_Timestamp"))),
            "prefill_kernel_sum_ns": prefill["kernel_sum_ns"],
            "prefill_busy_union_ns": prefill["busy_union_ns"],
            "prefill_span_ns": prefill["span_ns"],
            "prefill_gap_ns": prefill["gap_ns"],
            "prefill_stage_costs": prefill["stages"],
            "prefill_kernel_costs": prefill["kernels"],
            "decode_kernel_sum_ns": decode["kernel_sum_ns"],
            "decode_busy_union_ns": decode["busy_union_ns"],
            "decode_span_ns": decode["span_ns"],
            "decode_gap_ns": decode["gap_ns"],
            "decode_stage_costs": decode["stages"],
            "decode_kernel_costs": decode["kernels"],
            "by_prefill_chunk": attribution["by_prefill_chunk"],
            "limits": attribution["limitations"],
        }
        status = json.loads((evidence / f"{tag}.result.json").read_text())
        if status["exit_code"] != 0 or status["guard_error"] is not None or job["finish"] != "length":
            raise ValueError(f"{tag}: unsuccessful/partial benchmark request")

    output_hashes = [samples[tag]["output_ids_sha256_diagnostic_only"]
                     for tag in ("profile-a", "profile-b")]
    result = {
        "schema": "synapse-lie.glm53-prefill-kernel-cost-review.v1",
        "SPDX-License-Identifier": "MIT",
        "passed": True,
        "scope": "Offline replay of two saved 16K C1 rocprof traces; original frozen remote reviewer failed on a non-kernel stats CSV before attribution. This replay reports diagnostic stage costs only, not throughput or quality qualification.",
        "input_geometry": {"physical_tokens": 16384, "chunks": 8, "chunk_tokens": 2048,
                           "tg": 128, "cache": "off", "mtp": "off"},
        "output_ids_repeat_between_profile_runs": output_hashes[0] == output_hashes[1],
        "output_id_comparison_is_diagnostic_only": True,
        "samples": samples,
        "reviewer_sha256": sha(Path(__file__)),
        "trace_reader_sha256": sha(READER_PATH),
        "classifier_sha256": sha(ROOT / "tools/analyze-glm53-runtime-trace.py"),
    }
    destination = args.output
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
