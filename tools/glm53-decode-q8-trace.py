#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Attribute original GLM decode Q8 vector launches by ordered C17 role."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

Q8_NAME = "glm53_qwen::mul_mat_vec_q_moe<(glm53_qwen::ggml_type)8"
VOCAB_GRID = (4956160, 1, 1)
ROOT = Path(__file__).resolve().parents[1]
SOURCE_PINS = {
    "include/lie/glm53_roles.def": "cf040b1019298971ab6b72f4c67a42db734f7f14d900fdb0173b90af2c064c29",
    "src/models/glm53/session.c": "bbe43f1ce4053a7ca68fca32fa0929e671ed2d63535d94a8d107f4e1c7f64f4b",
    "src/models/glm53/qwen_quant.hip.cpp": "c7d139a59c68ac498f25f04e0a693825832a9c46c9b2925d8fde6ba2c35dad6b",
}
EXPECTED = {
    (131072, 1, 1): 90,
    (262144, 1, 1): 102,
    (65536, 1, 1): 84,
    (393216, 1, 1): 6,
    (524288, 1, 1): 11,
    (16384, 1, 64): 11,
    (4096, 1, 1): 68,
    (8192, 1, 64): 11,
    (49152, 1, 1): 11,
    (2048, 1, 1): 34,
    (16384, 1, 1): 11,
    VOCAB_GRID: 1,
}
SINGLE_ROLE = {
    (524288, 1, 1): "DSA_Q_B",
    (16384, 1, 64): "DSA_K_B_heads",
    (4096, 1, 1): "KDA_F_A_G_A",
    (8192, 1, 64): "DSA_V_B_heads",
    (49152, 1, 1): "DSA_Q_A",
    (2048, 1, 1): "KDA_beta",
    (16384, 1, 1): "DSA_KV_A_MQA",
    VOCAB_GRID: "vocabulary_head",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(grid, ordinal):
    if grid == (131072, 1, 1):
        layer = ordinal // 2
        if ordinal % 2 == 0:
            return ("DSA_output" if layer % 4 == 3 else "KDA_output"), layer
        return ("dense_FFN_down" if layer < 3 else "shared_FFN_down"), layer
    if grid == (262144, 1, 1):
        return ("KDA_V", "KDA_F_B", "KDA_G_B")[ordinal % 3], None
    if grid == (65536, 1, 1):
        return ("shared_FFN_gate", "shared_FFN_up")[ordinal % 2], None
    if grid == (393216, 1, 1):
        return ("dense_FFN_gate", "dense_FFN_up")[ordinal % 2], None
    return SINGLE_ROLE[grid], None


def analyze(trace_path, attribution_path):
    for name, expected in SOURCE_PINS.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Source role/launch order changed: {name}")
    source = json.loads(attribution_path.read_text())
    start = source["phase_boundary"]["decode_start_ns"]
    expected_tokens = source["profiled_job"]["output_tokens"]
    expected_q8 = next(s["duration_ns"] for s in source["phases"]["decode"]["stages"]
                       if s["name"] == "Qwen Q8 vectors")
    durations = defaultdict(list)
    maxima = {}
    counts = Counter()
    steps = 0
    with trace_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["Start_Timestamp"]) < start or Q8_NAME not in row["Kernel_Name"]:
                continue
            grid = tuple(int(row[f"Grid_Size_{axis}"]) for axis in "XYZ")
            if grid not in EXPECTED or counts[grid] >= EXPECTED[grid]:
                raise ValueError(f"Unexpected Q8 grid or count in step {steps}: {grid}")
            role, layer = classify(grid, counts[grid])
            duration = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            if duration < 0:
                raise ValueError("Negative kernel duration")
            durations[role].append(duration)
            if role not in maxima or duration > maxima[role]["duration_ns"]:
                maxima[role] = {"duration_ns": duration,
                                "dispatch_id": int(row["Dispatch_Id"]),
                                "step": steps, "layer": layer}
            counts[grid] += 1
            if grid == VOCAB_GRID:
                if counts != EXPECTED:
                    raise ValueError(f"Incomplete Q8 role sequence in step {steps}: {dict(counts)}")
                steps += 1
                counts.clear()
    if counts or steps != expected_tokens:
        raise ValueError(f"Expected {expected_tokens} complete decode steps, got {steps}")
    total = sum(sum(values) for values in durations.values())
    if total != expected_q8:
        raise ValueError(f"Q8 duration {total} differs from saved attribution {expected_q8}")
    roles = {role: {"calls": len(values), "sum_ns": sum(values),
                    "median_ns": statistics.median(values), "maximum": maxima[role]}
             for role, values in sorted(durations.items(), key=lambda item: -sum(item[1]))}
    outlier = maxima["DSA_output"]
    return {
        "schema": "synapse-lie.glm53-decode-q8-role-attribution.v1",
        "scope": "Saved original-model .155 16K/TG128 decode; source-order attribution, no new GPU run",
        "trace_sha256": sha256(trace_path),
        "attribution_sha256": sha256(attribution_path),
        "source_sha256": SOURCE_PINS,
        "decode_start_ns": start,
        "completed_steps": steps,
        "q8_calls": sum(len(values) for values in durations.values()),
        "q8_duration_ns": total,
        "decode_kernel_sum_ns": source["phases"]["decode"]["kernel_sum_ns"],
        "executor_decode_ns": source["profiled_job"]["decode_ns"],
        "roles": roles,
        "largest_dsa_output_call": outlier,
        "dsa_output_without_largest_call_ns": roles["DSA_output"]["sum_ns"] - outlier["duration_ns"],
        "q8_without_largest_dsa_output_call_ns": total - outlier["duration_ns"],
        "limits": "The outlier remains in all measured sums. Removing it is diagnostic arithmetic only. Role attribution requires the recorded C17 45-layer order and the exact per-step grid inventory; changed code or trace shape must fail rather than inherit these labels."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.trace, args.attribution)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
