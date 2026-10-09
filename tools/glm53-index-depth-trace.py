#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize saved GLM C1 ROCm index and sparse-PV trace by prompt depth.

This is an offline trace reader, not an inference benchmark. It expects one
complete 2K-aligned bounded-WMMA GLM prefill and checks dispatch counts; the
CSV alone cannot prove model, token-stream, or host identity.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


PHASES = (
    "query_pack", "wmma_score", "preview_topk", "key_max", "threshold",
    "exact_refine", "final_topk", "sparse_qk", "sparse_pv",
)
INDEX_PHASES = PHASES[:7]
TOPK = re.compile(r"glm53_index::partial_topk<[^>]*,\s*(true|false)>")
DECODE_SCORE_PREFIXES = ("index_scores(", "index_scores_prefill(")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(name):
    if "glm53_index::partial_topk<" in name:
        match = TOPK.search(name)
        if not match:
            raise ValueError("Unrecognized GLM top-k specialization: " + name)
        return "preview_topk" if match.group(1) == "true" else "final_topk"
    for prefix, phase in (
        ("index_pack_query_halves(", "query_pack"),
        ("index_scores_wmma16(", "wmma_score"),
        ("index_refine_key_max(", "key_max"),
        ("index_refine_threshold_bound(", "threshold"),
        ("index_refine_scores(", "exact_refine"),
        ("glm53_qwen_latent::latent_qk_stats(", "sparse_qk"),
        ("glm53_qwen_latent::latent_pv(", "sparse_pv"),
    ):
        if name.startswith(prefix):
            return phase
    return None


def analyze(path, prompt_tokens, chunk, layers):
    if chunk != 2048 or prompt_tokens <= chunk or prompt_tokens % chunk:
        raise ValueError("Expected a complete 2K-aligned GLM prompt")
    chunks = prompt_tokens // chunk - 1
    grouped = {phase: [] for phase in PHASES}
    decode_start = None
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing required ROCm kernel-trace columns")
        for row in reader:
            if row["Kind"] != "KERNEL_DISPATCH":
                continue
            name = row["Kernel_Name"]
            start = int(row["Start_Timestamp"])
            end = int(row["End_Timestamp"])
            if end < start:
                raise ValueError("Negative kernel duration")
            # Decode may use the original scalar score kernel or the
            # phase-specific F32 wave port. The bounded-WMMA prefill analyzed
            # here uses index_scores_wmma16 for every sparse chunk.
            if name.startswith(DECODE_SCORE_PREFIXES):
                decode_start = start if decode_start is None else min(decode_start, start)
            phase = classify(name)
            if phase:
                grouped[phase].append((start, end - start))
    if decode_start is None:
        raise ValueError("No original single-token decode marker; prefill boundary is unknown")
    for phase in PHASES:
        grouped[phase] = sorted(x for x in grouped[phase] if x[0] < decode_start)
    expected = {phase: layers * chunks for phase in INDEX_PHASES}
    expected.update({phase: layers * chunks * (chunk // 64)
                     for phase in ("sparse_qk", "sparse_pv")})
    for phase, count in expected.items():
        if len(grouped[phase]) != count:
            raise ValueError(f"{phase}: expected {count} calls, found {len(grouped[phase])}")
    table = []
    for i in range(chunks):
        by_phase = {}
        for phase in PHASES:
            per_chunk = layers * (chunk // 64 if phase.startswith("sparse_") else 1)
            by_phase[phase] = sum(duration for _, duration in
                                  grouped[phase][i * per_chunk:(i + 1) * per_chunk])
        by_phase["index_total"] = sum(by_phase[phase] for phase in INDEX_PHASES)
        table.append({"prompt_depth_tokens": (i + 2) * chunk,
                      "duration_ns": by_phase})
    by_layer = []
    for slot in range(layers):
        by_phase = {}
        for phase in ("wmma_score", "exact_refine", "sparse_pv"):
            calls_per_layer = chunk // 64 if phase == "sparse_pv" else 1
            by_phase[phase] = sum(
                duration
                for i in range(chunks)
                for _, duration in grouped[phase][
                    (i * layers + slot) * calls_per_layer:
                    (i * layers + slot + 1) * calls_per_layer
                ]
            )
        by_layer.append({"model_layer": 4 * slot + 3, "duration_ns": by_phase})
    totals = {phase: sum(duration for _, duration in grouped[phase]) for phase in PHASES}
    totals["index_total"] = sum(totals[phase] for phase in INDEX_PHASES)
    if not totals["index_total"]:
        raise ValueError("Index duration is zero")
    return {
        "schema": "synapse-lie.glm53-index-depth-trace.v1",
        "scope": "Saved C1 ROCm trace only; dispatch counts checked, model/token identity require a separate parent receipt, no new GPU run or high-context rate inference",
        "trace": str(path),
        "trace_sha256": sha256_file(path),
        "prompt_tokens": prompt_tokens,
        "chunk_tokens": chunk,
        "dsa_layers": layers,
        "decode_boundary_timestamp_ns": decode_start,
        "expected_calls": expected,
        "total_duration_ns": totals,
        "exact_refine_share_of_index_percent": round(
            100 * totals["exact_refine"] / totals["index_total"], 6),
        "wmma_score_share_of_index_percent": round(
            100 * totals["wmma_score"] / totals["index_total"], 6),
        "by_prompt_depth": table,
        "by_dsa_layer": by_layer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--dsa-layers", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dsa_layers <= 0:
        parser.error("--dsa-layers must be positive")
    result = analyze(args.trace, args.prompt_tokens, args.chunk, args.dsa_layers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
