#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check complete witness validation and prefix-aligned numerical comparison."""

import array
import hashlib
import importlib.util
import json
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
        changed = write_case(root, "changed", [1, 2], [[0, 1.5, 1], [1, 0, 2], [2, 1, 0]])
        result = module.compare(loaded, module.read_witness(*changed))
        assert result["classification"] == "numeric_difference_same_ids"
        assert result["max_abs"] == 0.5 and result["aligned_frontiers"] == 3
        diverged = write_case(root, "diverged", [0, 2], [[2, 1, 0], [0, 0, 9], [9, 0, 0]])
        result = module.compare(loaded, module.read_witness(*diverged))
        assert result["classification"] == "output_divergence"
        assert result["first_different_output_index"] == 0
        assert result["aligned_frontiers"] == 1 and result["excluded_after_prefix_divergence"] == 4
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
    print("GLM quality comparison: exact, numeric, divergent and invalid witnesses pass")


if __name__ == "__main__":
    main()
