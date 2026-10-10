#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare aligned GLM logits; numerical differences are not task-quality verdicts."""

import argparse
import array
import hashlib
import json
import math
import pathlib
import sys


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_witness(report_path, binary_path):
    lines = pathlib.Path(report_path).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in lines]
    if len(rows) < 3 or rows[0].get("event") != "identity" or rows[-1].get("event") != "complete":
        raise ValueError("witness has no complete run")
    identity, complete = rows[0], rows[-1]
    if identity.get("schema") != "synapse-lie.glm53-quality.v1" or identity.get("suite") != "glm-quality":
        raise ValueError("unexpected witness schema")
    if not isinstance(identity.get("model"), str) or not identity["model"]:
        raise ValueError("missing model identity")
    if complete.get("run_complete") is not True:
        raise ValueError("run completion marker missing")
    outputs = complete.get("output_ids")
    if not isinstance(outputs, list) or any(type(token) is not int or token < 0 for token in outputs):
        raise ValueError("invalid output IDs")
    if complete.get("output_tokens") != len(outputs) or complete.get("frontiers") != len(outputs) + 1:
        raise ValueError("inconsistent output/frontier counts")
    frontiers = rows[1:-1]
    if len(frontiers) != len(outputs) + 1:
        raise ValueError("missing frontier")
    capacity = identity.get("context_capacity")
    prompt = identity.get("prompt_tokens")
    if type(prompt) is not int or type(capacity) is not int or not 0 < prompt <= capacity:
        raise ValueError("invalid context")
    chunk, limit = identity.get("prefill_chunk"), identity.get("output_limit")
    if (type(chunk) is not int or not 1 <= chunk <= 2048 or
            type(limit) is not int or not 1 <= limit <= 256 or prompt + limit > capacity):
        raise ValueError("invalid execution settings")
    if (type(complete.get("stopped")) is not bool or len(outputs) > limit or
            (len(outputs) < limit and not complete["stopped"])):
        raise ValueError("inconsistent completion length")
    for field in ("file_sha256", "physical_ids_sha256"):
        value = identity.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid {field}")
    vocab = complete.get("float_count_per_frontier")
    if type(vocab) is not int or not 1 < vocab <= 1048576:
        raise ValueError("invalid vocabulary size")
    chunks = []
    with open(binary_path, "rb") as stream:
        for index, row in enumerate(frontiers):
            expected_phase = "prefill" if index == 0 else "decode"
            expected_id = -1 if index == 0 else outputs[index - 1]
            offset = index * vocab * 4
            if (row.get("event") != "frontier" or row.get("phase") != expected_phase or
                    row.get("decode_step") != index or row.get("emitted_id") != expected_id or
                    row.get("offset_bytes") != offset or row.get("float_count") != vocab):
                raise ValueError(f"misaligned frontier {index}")
            data = stream.read(vocab * 4)
            if len(data) != vocab * 4 or hashlib.sha256(data).hexdigest() != row.get("sha256"):
                raise ValueError(f"missing or corrupt binary frontier {index}")
            values = array.array("f")
            values.frombytes(data)
            if sys.byteorder != "little":
                values.byteswap()
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"non-finite frontier {index}")
            best = max(range(vocab), key=values.__getitem__)
            if row.get("argmax_id") != best:
                raise ValueError(f"incorrect argmax at frontier {index}")
            if index and frontiers[index - 1]["argmax_id"] != outputs[index - 1]:
                raise ValueError(f"non-greedy output at frontier {index}")
            chunks.append(values)
        if stream.read(1):
            raise ValueError("unexpected trailing binary data")
    return identity, outputs, frontiers, chunks


def distribution_difference(control, candidate):
    """Temperature-one distributions; the saved control is not a quality oracle.

    Compute log probabilities before exponentiation so an underflowed candidate
    probability cannot turn a finite KL into a spurious infinity. Center first:
    a constant logit offset changes neither distribution nor these metrics.
    """
    def normalized(values):
        maximum = max(values)
        centered = [value - maximum for value in values]
        log_total = math.log(math.fsum(math.exp(value) for value in centered))
        logs = [value - log_total for value in centered]
        return logs, [math.exp(value) for value in logs]

    a_log, a_prob = normalized(control)
    b_log, b_prob = normalized(candidate)
    tv = 0.5 * math.fsum(abs(x - y) for x, y in zip(a_prob, b_prob))
    kl = math.fsum(p * (x - y) for p, x, y in zip(a_prob, a_log, b_log))
    return {"total_variation": tv, "kl_control_to_candidate_nats": max(0.0, kl)}


def argmax_margin(values, best):
    return values[best] - max(value for index, value in enumerate(values) if index != best)


def compare(control, candidate):
    left, right = control, candidate
    a, a_ids, a_rows, a_chunks = left
    b, b_ids, b_rows, b_chunks = right
    fixed = ("model", "physical_ids_sha256", "file_sha256", "prompt_tokens", "context_capacity",
             "prefill_chunk", "output_limit")
    if any(a.get(key) != b.get(key) for key in fixed):
        raise ValueError("witness inputs or execution settings differ")
    common = 0
    for x, y in zip(a_ids, b_ids):
        if x != y:
            break
        common += 1
    same_ids = a_ids == b_ids
    aligned = min(len(a_rows), len(b_rows), common + 1)
    details = []
    total_squared = 0.0
    total_values = 0
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for index in range(aligned):
        av, bv = a_chunks[index], b_chunks[index]
        if len(av) != len(bv):
            raise ValueError("vocabulary size differs")
        squared = 0.0
        max_abs = max_rel = 0.0
        for x, y in zip(av, bv):
            difference = abs(x - y)
            squared += difference * difference
            max_abs = max(max_abs, difference)
            max_rel = max(max_rel, difference / max(abs(x), 1e-6))
        total_squared += squared
        total_values += len(av)
        maximum_absolute = max(maximum_absolute, max_abs)
        maximum_relative = max(maximum_relative, max_rel)
        details.append({
            "phase": "prefill" if index == 0 else "decode",
            "decode_step": index,
            "control_argmax_id": a_rows[index]["argmax_id"],
            "candidate_argmax_id": b_rows[index]["argmax_id"],
            "argmax_changed": a_rows[index]["argmax_id"] != b_rows[index]["argmax_id"],
            "control_argmax_margin": argmax_margin(av, a_rows[index]["argmax_id"]),
            "candidate_argmax_margin": argmax_margin(bv, b_rows[index]["argmax_id"]),
            "max_abs": max_abs,
            "max_rel_floor_1e_6": max_rel,
            "rmse": math.sqrt(squared / len(av)),
            "byte_equal": a_rows[index]["sha256"] == b_rows[index]["sha256"],
            **distribution_difference(av, bv),
        })
    exact = same_ids and len(a_rows) == len(b_rows) and all(d["byte_equal"] for d in details)
    return {
        "schema": "synapse-lie.glm53-quality-comparison.v1",
        "physical_ids_sha256": a["physical_ids_sha256"],
        "prompt_tokens": a["prompt_tokens"],
        "control_output_tokens": len(a_ids),
        "candidate_output_tokens": len(b_ids),
        "same_output_ids": same_ids,
        "first_different_output_index": None if same_ids else common,
        "aligned_frontiers": aligned,
        "excluded_after_prefix_divergence": (len(a_rows) - aligned) + (len(b_rows) - aligned),
        "max_abs": maximum_absolute,
        "max_rel_floor_1e_6": maximum_relative,
        "rmse": math.sqrt(total_squared / total_values),
        "classification": "byte_exact" if exact else (
            "output_divergence" if not same_ids else "numeric_difference_same_ids"),
        "assessment_scope": "numerical_comparison_on_shared_generated_prefix_only",
        "task_quality_assessed": False,
        "task_quality_verdict": "unassessed",
        "quality_threshold_applied": False,
        "mean_total_variation": math.fsum(d["total_variation"] for d in details) / aligned,
        "max_total_variation": max(d["total_variation"] for d in details),
        "mean_kl_control_to_candidate_nats": math.fsum(
            d["kl_control_to_candidate_nats"] for d in details) / aligned,
        "max_kl_control_to_candidate_nats": max(
            d["kl_control_to_candidate_nats"] for d in details),
        "distribution_temperature": 1.0,
        "frontiers": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-report", required=True)
    parser.add_argument("--control-logits", required=True)
    parser.add_argument("--candidate-report", required=True)
    parser.add_argument("--candidate-logits", required=True)
    parser.add_argument("--output", required=True, help="new JSON file; existing files are refused")
    args = parser.parse_args()
    try:
        control = read_witness(args.control_report, args.control_logits)
        candidate = read_witness(args.candidate_report, args.candidate_logits)
        result = compare(control, candidate)
        with open(args.output, "x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Invalid GLM quality witness: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
