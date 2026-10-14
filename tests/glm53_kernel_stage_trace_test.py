#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic ROCm timestamp checks for the kernel-only GLM stage reader."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "glm53_kernel_stage_trace", ROOT / "tools/glm53-kernel-stage-trace.py")
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


def fixture(path, decode_calls=128):
    rows = [
        ("__amd_rocclr_fillBufferAligned", 0, 10),
        ("batch_embeddings(float*)", 20, 30),
        ("index_scores_wmma16(float*)", 35, 45),
        ("batch_embeddings(float*)", 100, 110),
        ("glm53_index::partial_topk<8192u,256u,true,true>", 115, 125),
    ]
    rows += [("embedding_vector(float*)", 200 + i * 10, 205 + i * 10)
             for i in range(decode_calls)]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"))
        writer.writeheader()
        for name, start, end in reversed(rows):
            writer.writerow({"Kind": "KERNEL_DISPATCH", "Kernel_Name": name,
                             "Start_Timestamp": start, "End_Timestamp": end})


class KernelStageTraceTest(unittest.TestCase):
    def test_unsorted_trace_has_exact_phase_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            trace = Path(root) / "kernel.csv"
            fixture(trace)
            result = READER.analyze(trace, 4096)
            self.assertEqual(result["phase_boundary_ns"],
                             {"prefill_start": 20, "decode_start": 200})
            self.assertEqual(result["phases"]["prefill"]["kernel_sum_ns"], 40)
            self.assertEqual(result["phases"]["prefill"]["busy_union_ns"], 40)
            self.assertEqual(result["phases"]["prefill"]["gap_ns"], 140)
            self.assertEqual(result["phases"]["decode"]["calls"], 128)
            self.assertEqual(result["by_prefill_chunk"][0]["prompt_depth_tokens"], 2048)
            self.assertEqual(result["by_prefill_chunk"][1]["prompt_depth_tokens"], 4096)
            self.assertEqual(READER.RUNTIME.category("index_refine_key_max_parts(float*)"),
                             "DSA index refinement key maximum")

    def test_incomplete_decode_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            trace = Path(root) / "kernel.csv"
            fixture(trace, decode_calls=127)
            with self.assertRaisesRegex(ValueError, "Incomplete GLM"):
                READER.analyze(trace, 4096)

    def test_profile_output_must_match_canonical_ids(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            trace = directory / "kernel.csv"
            fixture(trace)
            review = {"schema": "synapse-lie.glm53-core-rate-review.v1",
                      "prompt_tokens": 4096, "context_capacity": 4224,
                      "input_ids_sha256": "physical-input",
                      "output_ids_sha256": "greedy-output", "output_tokens": 128}
            profile = directory / "profile.json"
            control = directory / "control.json"
            profile.write_text(json.dumps(review))
            control.write_text(json.dumps(review))
            command = [sys.executable, str(ROOT / "tools/glm53-kernel-stage-trace.py"),
                       "--trace", str(trace), "--profile-review", str(profile),
                       "--control-review", str(control), "--output"]
            good = subprocess.run(command + [str(directory / "good.json")],
                                  capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertTrue(json.loads((directory / "good.json").read_text())[
                "same_input_and_output_ids"])
            control.write_text(json.dumps(review | {"output_ids_sha256": "different"}))
            bad = subprocess.run(command + [str(directory / "bad.json")],
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((directory / "bad.json").exists())


if __name__ == "__main__":
    unittest.main()
