#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Attribute original BF16 group kernels by the verified GLM prefill call order."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path


ROLES = ("index_key", "pool_gate", "index_query", "index_weight")


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def analyze(trace, prompt_tokens):
    if prompt_tokens < 2048 or prompt_tokens % 2048:
        raise ValueError("Expected complete 2K prompt chunks")
    chunks = prompt_tokens // 2048
    times = defaultdict(lambda: {"calls": 0, "duration_ns": 0})
    by_chunk = []
    chunk = -1
    run = []
    prefill_done = False
    first_decode = None
    selected = []

    def flush(next_name):
        nonlocal run
        if not run:
            return
        if chunk < 0 or prefill_done:
            raise ValueError("BF16 group outside prefill")
        if len(run) == 1 and next_name == "hc_split_collapse":
            roles = ("mhc",)
        elif len(run) == (2 if chunk == 0 else 4) and next_name == "latent_store":
            roles = ROLES[:len(run)]
        else:
            raise ValueError(f"Unexpected BF16 run of {len(run)} at chunk {chunk}")
        for role, duration in zip(roles, run):
            times[role]["calls"] += 1
            times[role]["duration_ns"] += duration
            by_chunk[chunk][role]["calls"] += 1
            by_chunk[chunk][role]["duration_ns"] += duration
        run = []

    with trace.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing ROCm kernel-trace columns")
        for row in reader:
            if row["Kind"] != "KERNEL_DISPATCH":
                continue
            name = row["Kernel_Name"].split("(", 1)[0]
            if name not in {"batch_embeddings", "embedding_vector", "bf16_group",
                            "hc_split_collapse", "latent_store"}:
                continue
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if end < start:
                raise ValueError("Invalid GPU timestamps")
            selected.append((start, end, name))
    # The ROCm CSV contains slightly out-of-order fill/routing records. Sort
    # only the five source-graph markers needed for this attribution.
    selected.sort()
    for start, end, name in selected:
        if name == "batch_embeddings":
            if run:
                raise ValueError("BF16 run crosses a chunk boundary")
            chunk += 1
            if chunk >= chunks or prefill_done:
                raise ValueError("Extra prefill chunk")
            by_chunk.append(defaultdict(lambda: {"calls": 0, "duration_ns": 0}))
        elif name == "embedding_vector" and first_decode is None:
            flush(name)
            first_decode = start
            prefill_done = True
        if chunk < 0 or prefill_done:
            continue
        if name == "bf16_group":
            run.append(end - start)
        else:
            flush(name)
    if run or chunk + 1 != chunks or first_decode is None:
        raise ValueError("Incomplete BF16 prefill trace")
    for index, row in enumerate(by_chunk):
        expected = {"mhc": 90, "index_key": 11, "pool_gate": 11,
                    "index_query": 0 if index == 0 else 11,
                    "index_weight": 0 if index == 0 else 11}
        actual = {role: row[role]["calls"] for role in expected}
        if actual != expected:
            raise ValueError(f"BF16 role geometry differs at chunk {index}: {actual}")
    expected_calls = 90 * chunks + 22 + 44 * (chunks - 1)
    total_calls = sum(value["calls"] for value in times.values())
    if total_calls != expected_calls:
        raise ValueError("BF16 total call count differs from the GLM graph")
    return {"schema": "synapse-lie.glm53-bf16-role-trace.v1",
            "SPDX-License-Identifier": "MIT",
            "scope": "Saved original-model ROCm kernel trace; diagnostic GPU time, not canonical PP/TG",
            "trace_sha256": sha256(trace), "reader_sha256": sha256(Path(__file__)),
            "prompt_tokens": prompt_tokens, "prefill_chunks": chunks,
            "total_calls": total_calls,
            "total_duration_ns": sum(value["duration_ns"] for value in times.values()),
            "roles": dict(times),
            "by_chunk": [{"prompt_depth_tokens": (index + 1) * 2048,
                          "roles": dict(row)} for index, row in enumerate(by_chunk)],
            "checks": {"mhc_follows_hc_split": True,
                       "index_roles_follow_source_order": True,
                       "each_chunk_matches_layer_geometry": True},
            "limits": ["Five relevant marker families are sorted by GPU start timestamp; the full ROCm CSV is not globally ordered.",
                       "Kernels can overlap; sums are diagnostic and are not wall time.",
                       "The trace has no weights or model-level numerical attribution."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.trace, args.prompt_tokens)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"calls": report["total_calls"],
                      "seconds": report["total_duration_ns"] / 1e9,
                      "roles": report["roles"]}))


if __name__ == "__main__":
    main()
