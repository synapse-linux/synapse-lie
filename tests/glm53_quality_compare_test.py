#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check complete witness validation and prefix-aligned numerical comparison."""

import array
import hashlib
import importlib.util
import json
import math
import pathlib
import tempfile
import sys


def write_case(root, name, outputs, vectors, ids_hash="a" * 64):
    report, binary = root / (name + ".jsonl"), root / (name + ".bin")
    identity = {
        "event": "identity", "schema": "synapse-lie.glm53-quality.v1", "suite": "glm-quality",
        "model": "original.gguf", "file_sha256": "b" * 64, "physical_ids_sha256": ids_hash,
        "prompt_tokens": 3, "context_capacity": 8, "prefill_chunk": 2, "output_limit": 2,
    }
    rows = [identity]
    with binary.open("wb") as stream:
        for index, values in enumerate(vectors):
            raw = array.array("f", values).tobytes()
            stream.write(raw)
            rows.append({
                "event": "frontier", "phase": "prefill" if index == 0 else "decode",
                "decode_step": index, "emitted_id": -1 if index == 0 else outputs[index - 1],
                "offset_bytes": index * len(raw), "float_count": len(values),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "argmax_id": max(range(len(values)), key=values.__getitem__),
            })
    rows.append({"event": "complete", "run_complete": True, "output_ids": outputs,
                 "output_tokens": len(outputs), "frontiers": len(vectors),
                 "stopped": len(outputs) < identity["output_limit"],
                 "float_count_per_frontier": len(vectors[0])})
    report.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return report, binary


def rejected(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("invalid witness accepted")


def main():
    spec = importlib.util.spec_from_file_location("glm_quality", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix="glm53-quality-compare-") as scratch:
        root = pathlib.Path(scratch)
        same = write_case(root, "same", [1, 2], [[0, 2, 1], [1, 0, 2], [2, 1, 0]])
        loaded = module.read_witness(*same)
        exact = module.compare(loaded, loaded)
        assert exact["classification"] == "byte_exact" and exact["aligned_frontiers"] == 3
        assert exact["task_quality_assessed"] is False and exact["task_quality_verdict"] == "unassessed"
        assert exact["max_total_variation"] == exact["max_kl_control_to_candidate_nats"] == 0
        changed = write_case(root, "changed", [1, 2], [[0, 1.5, 1], [1, 0, 2], [2, 1, 0]])
        result = module.compare(loaded, module.read_witness(*changed))
        assert result["classification"] == "numeric_difference_same_ids"
        assert result["max_abs"] == 0.5 and result["aligned_frontiers"] == 3
        assert result["frontiers"][0]["control_argmax_margin"] == 1
        assert result["frontiers"][0]["candidate_argmax_margin"] == 0.5
        diverged = write_case(root, "diverged", [0, 2], [[2, 1, 0], [0, 0, 9], [9, 0, 0]])
        result = module.compare(loaded, module.read_witness(*diverged))
        assert result["classification"] == "output_divergence"
        assert result["first_different_output_index"] == 0
        assert result["aligned_frontiers"] == 1 and result["excluded_after_prefix_divergence"] == 4
        assert result["task_quality_verdict"] == "unassessed"
        # Large drift after the first unequal history must not enter the score.
        assert result["max_abs"] == 2
        # Greedy can change on an arbitrarily small, near-tied perturbation.
        near_a = write_case(root, "near-a", [0], [[1, 0.999999], [2, 1]])
        near_b = write_case(root, "near-b", [1], [[0.999999, 1], [1, 2]])
        near = module.compare(module.read_witness(*near_a), module.read_witness(*near_b))
        assert near["classification"] == "output_divergence"
        assert 0 < near["max_total_variation"] < 1e-6
        assert near["task_quality_verdict"] == "unassessed" and not near["quality_threshold_applied"]
        # Raw logit RMSE can be large while the probabilities are unchanged.
        shifted = write_case(root, "shifted", [1, 2], [[100, 102, 101], [101, 100, 102], [102, 101, 100]])
        result = module.compare(loaded, module.read_witness(*shifted))
        assert result["rmse"] == 100 and result["classification"] == "numeric_difference_same_ids"
        assert result["max_total_variation"] == result["max_kl_control_to_candidate_nats"] == 0
        # Analytic two-category distributions: (3/4,1/4) versus (1/4,3/4).
        distance = module.distribution_difference([math.log(3), 0], [0, math.log(3)])
        assert math.isclose(distance["total_variation"], 0.5, abs_tol=1e-14)
        assert math.isclose(distance["kl_control_to_candidate_nats"], 0.5 * math.log(3), abs_tol=1e-14)
        # Candidate probability underflows, but its log probability is finite.
        distance = module.distribution_difference([1000, -1000], [-1000, 1000])
        assert distance["total_variation"] == 1 and distance["kl_control_to_candidate_nats"] == 2000
        mismatch = write_case(root, "mismatch", [1, 2], [[0, 2, 1], [1, 0, 2], [2, 1, 0]], "c" * 64)
        rejected(lambda: module.compare(loaded, module.read_witness(*mismatch)))
        corrupt = write_case(root, "corrupt", [1, 2], [[0, 2, 1], [1, 0, 2], [2, 1, 0]])
        with corrupt[1].open("ab") as stream:
            stream.write(b"x")
        rejected(lambda: module.read_witness(*corrupt))
        incomplete = write_case(root, "incomplete", [1, 2], [[0, 2, 1], [1, 0, 2], [2, 1, 0]])
        incomplete[0].write_text(incomplete[0].read_text().replace('"run_complete": true',
                                                                     '"run_complete": false'),
                                 encoding="utf-8")
        rejected(lambda: module.read_witness(*incomplete))
        invalid_settings = write_case(root, "invalid-settings", [1, 2], [[0, 2, 1], [1, 0, 2], [2, 1, 0]])
        records = [json.loads(line) for line in invalid_settings[0].read_text().splitlines()]
        del records[0]["prefill_chunk"]
        invalid_settings[0].write_text("".join(json.dumps(row) + "\n" for row in records))
        rejected(lambda: module.read_witness(*invalid_settings))
        short = write_case(root, "short", [1], [[0, 2, 1], [1, 0, 2]])
        short[0].write_text(short[0].read_text().replace('"stopped": true', '"stopped": false'))
        rejected(lambda: module.read_witness(*short))
    print("GLM numerical comparison: alignment, analytic distributions, near ties, offsets and invalid witnesses pass; task quality unassessed")


if __name__ == "__main__":
    main()
