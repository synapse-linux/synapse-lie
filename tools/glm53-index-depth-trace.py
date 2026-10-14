#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize saved GLM C1 ROCm index and sparse-PV trace by prompt depth.

This is an offline trace reader, not an inference benchmark. It expects one
complete 2K-aligned bounded-WMMA GLM prefill and checks dispatch counts; the
CSV alone cannot prove model, token-stream, or host identity. Selector modes
are checked against each complete chunk's ending pool count.
"""

import argparse
from collections import Counter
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
TOPK_GEOMETRY = re.compile(
    r"glm53_index::partial_topk<(\d+)u?,\s*(\d+)u?,\s*(true|false),\s*(true|false)>"
)
DECODE_SCORE_PREFIXES = ("index_scores(", "index_scores_prefill(")


def topk_geometry(name):
    match = TOPK_GEOMETRY.search(name)
    if not match:
        raise ValueError("Unrecognized GLM top-k geometry: " + name)
    rows = int(match.group(1))
    threads = int(match.group(2))
    if (rows not in (0, 8192, 16384, 32768)
            or threads != (512 if rows in (0, 32768) else 256)
            or match.group(3) != ("false" if rows == 0 else "true")):
        raise ValueError("Unsupported GLM top-k geometry: " + name)
    return ("streaming" if rows == 0 else f"resident-{rows}"), match.group(4) == "true"


def expected_topk_mode(depth):
    pools = depth // 4
    for rows in (8192, 16384, 32768):
        if pools <= rows:
            return f"resident-{rows}"
    return "streaming"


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
        ("index_refine_key_max_parts(", "key_max"),
        ("index_refine_key_max_merge(", "key_max"),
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
    selectors = {phase: [] for phase in ("preview_topk", "final_topk")}
    keymax_dispatches = []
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
                if phase == "key_max":
                    kind = ("parts" if name.startswith("index_refine_key_max_parts(") else
                            "merge" if name.startswith("index_refine_key_max_merge(") else
                            "scalar")
                    keymax_dispatches.append((start, kind))
                if phase in selectors:
                    mode, preview = topk_geometry(name)
                    if preview != (phase == "preview_topk"):
                        raise ValueError("GLM top-k phase/geometry disagreement")
                    selectors[phase].append((start, mode, end - start))
    if decode_start is None:
        raise ValueError("No original single-token decode marker; prefill boundary is unknown")
    for phase in PHASES:
        grouped[phase] = sorted(x for x in grouped[phase] if x[0] < decode_start)
    for phase in selectors:
        selectors[phase] = sorted(x for x in selectors[phase] if x[0] < decode_start)
    keymax_dispatches = sorted(x for x in keymax_dispatches if x[0] < decode_start)
    early = sum((i + 2) * chunk < 32768 for i in range(chunks))
    late = chunks - early
    kinds = Counter(kind for _, kind in keymax_dispatches)
    if kinds == Counter({"scalar": layers * chunks}):
        keymax_mode = "scalar"
    elif kinds == Counter({"scalar": layers * early,
                           "parts": layers * late,
                           "merge": layers * late}):
        keymax_mode = "split-after-32k"
    else:
        raise ValueError(f"Unrecognized key-maximum dispatch counts: {dict(kinds)}")
    expected = {phase: layers * chunks for phase in INDEX_PHASES}
    expected["key_max"] = layers * (chunks + late if keymax_mode == "split-after-32k" else chunks)
    expected.update({phase: layers * chunks * (chunk // 64)
                     for phase in ("sparse_qk", "sparse_pv")})
    for phase, count in expected.items():
        if len(grouped[phase]) != count:
            raise ValueError(f"{phase}: expected {count} calls, found {len(grouped[phase])}")
    table = []
    by_selector_mode = {}
    phase_offsets = {phase: 0 for phase in PHASES}
    for i in range(chunks):
        depth = (i + 2) * chunk
        expected_mode = expected_topk_mode(depth)
        by_phase = {}
        for phase in PHASES:
            calls_per_layer = (chunk // 64 if phase.startswith("sparse_") else
                               2 if (phase == "key_max" and keymax_mode == "split-after-32k"
                                     and depth >= 32768) else 1)
            per_chunk = layers * calls_per_layer
            start = phase_offsets[phase]
            if phase == "key_max":
                actual_kinds = Counter(kind for _, kind in keymax_dispatches[start:start + per_chunk])
                expected_kinds = (Counter({"parts": layers, "merge": layers})
                                  if calls_per_layer == 2 else Counter({"scalar": layers}))
                if actual_kinds != expected_kinds:
                    raise ValueError(f"key_max at depth {depth}: {dict(actual_kinds)}")
            by_phase[phase] = sum(duration for _, duration in
                                  grouped[phase][start:start + per_chunk])
            phase_offsets[phase] += per_chunk
        by_phase["index_total"] = sum(by_phase[phase] for phase in INDEX_PHASES)
        for phase in selectors:
            selected = selectors[phase][i * layers:(i + 1) * layers]
            if len(selected) != layers or any(mode != expected_mode for _, mode, _ in selected):
                raise ValueError(
                    f"{phase} at depth {depth}: expected {layers} {expected_mode} calls"
                )
            entry = by_selector_mode.setdefault(expected_mode, {
                "preview_topk_calls": 0, "preview_topk_ns": 0,
                "final_topk_calls": 0, "final_topk_ns": 0,
            })
            entry[phase + "_calls"] += len(selected)
            entry[phase + "_ns"] += sum(duration for _, _, duration in selected)
        table.append({"prompt_depth_tokens": depth,
                      "selector_mode": expected_mode, "duration_ns": by_phase})
    if any(phase_offsets[phase] != len(grouped[phase]) for phase in PHASES):
        raise ValueError("Chunk phase offsets did not consume the complete trace")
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
        "schema": "synapse-lie.glm53-index-depth-trace.v2",
        "scope": "Saved C1 ROCm trace only; dispatch counts checked, model/token identity require a separate parent receipt, no new GPU run or high-context rate inference",
        "trace": str(path),
        "trace_sha256": sha256_file(path),
        "prompt_tokens": prompt_tokens,
        "chunk_tokens": chunk,
        "dsa_layers": layers,
        "decode_boundary_timestamp_ns": decode_start,
        "expected_calls": expected,
        "key_max_dispatch": keymax_mode,
        "total_duration_ns": totals,
        "by_selector_mode": by_selector_mode,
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
