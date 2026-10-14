#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Focused offline checks for the saved GLM index-depth trace reader."""

import csv
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "tools/glm53-index-depth-trace.py"
SPEC = importlib.util.spec_from_file_location("glm53_index_depth_trace", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

INDEX_NAMES = (
    "index_pack_query_halves(float const*)",
    "index_scores_wmma16(float*)",
    "glm53_index::partial_topk<8192, 256, true, true>",
    "index_refine_key_max(float*)",
    "index_refine_threshold_bound(float*)",
    "index_refine_scores(float*)",
    "glm53_index::partial_topk<8192, 256, true, false>",
)


def names_for_depth(depth, split_keymax=True):
    pools = depth // 4
    rows = next((r for r in (8192, 16384, 32768) if pools <= r), 0)
    threads = 512 if rows in (0, 32768) else 256
    resident = "false" if rows == 0 else "true"
    names = list(INDEX_NAMES)
    names[2] = f"glm53_index::partial_topk<{rows}u, {threads}u, {resident}, true>"
    names[6] = f"glm53_index::partial_topk<{rows}u, {threads}u, {resident}, false>"
    if split_keymax and depth >= 32768:
        names[3:4] = ["index_refine_key_max_parts(float*)",
                      "index_refine_key_max_merge(float*)"]
    return names


class IndexDepthTraceTest(unittest.TestCase):
    def write_trace(self, path, decode_name, prompt_tokens=4096, layers=1,
                    split_keymax=True):
        names = []
        for chunk_index in range(prompt_tokens // 2048 - 1):
            depth = (chunk_index + 2) * 2048
            for _ in range(layers):
                names.extend(names_for_depth(depth, split_keymax))
                names.extend(["glm53_qwen_latent::latent_qk_stats(float*)"] * 32)
                names.extend(["glm53_qwen_latent::latent_pv(float*)"] * 32)
        names.append(decode_name)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"))
            writer.writeheader()
            for i, name in enumerate(names):
                writer.writerow({"Kind": "KERNEL_DISPATCH", "Kernel_Name": name,
                                 "Start_Timestamp": 100 + i * 10,
                                 "End_Timestamp": 105 + i * 10})
        return 100 + (len(names) - 1) * 10

    def test_scalar_and_wave_decode_boundaries(self):
        for name in ("index_scores(float*)", "index_scores_prefill(float*)"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "trace.csv"
                boundary = self.write_trace(path, name)
                result = MODULE.analyze(path, 4096, 2048, 1)
                self.assertEqual(result["decode_boundary_timestamp_ns"], boundary)
                self.assertEqual(result["total_duration_ns"]["index_total"], 35)
                self.assertEqual(result["total_duration_ns"]["sparse_qk"], 160)
                self.assertEqual(result["total_duration_ns"]["sparse_pv"], 160)
                self.assertEqual(result["trace_sha256"],
                                 hashlib.sha256(path.read_bytes()).hexdigest())

    def test_256k_prompt_depth_without_gpu(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.csv"
            boundary = self.write_trace(path, "index_scores_prefill(float*)",
                                        prompt_tokens=262144, layers=1)
            with mock.patch.object(Path, "read_bytes",
                                   side_effect=AssertionError("whole-file read")):
                result = MODULE.analyze(path, 262144, 2048, 1)
            self.assertEqual(result["decode_boundary_timestamp_ns"], boundary)
            self.assertEqual(result["schema"], "synapse-lie.glm53-index-depth-trace.v2")
            self.assertEqual(len(result["by_prompt_depth"]), 127)
            self.assertEqual(result["by_prompt_depth"][-1]["prompt_depth_tokens"],
                             262144)
            self.assertEqual(result["expected_calls"]["exact_refine"], 127)
            self.assertEqual(result["expected_calls"]["key_max"], 240)
            self.assertEqual(result["key_max_dispatch"], "split-after-32k")
            self.assertEqual(result["expected_calls"]["sparse_pv"], 4064)
            self.assertEqual(result["by_prompt_depth"][62]["selector_mode"],
                             "resident-32768")
            self.assertEqual(result["by_prompt_depth"][63]["selector_mode"],
                             "streaming")
            self.assertEqual(result["by_selector_mode"]["streaming"]["preview_topk_calls"],
                             64)
            self.assertEqual(result["by_selector_mode"]["streaming"]["final_topk_calls"],
                             64)
            self.assertEqual({mode: row["preview_topk_calls"]
                              for mode, row in result["by_selector_mode"].items()},
                             {"resident-8192": 15, "resident-16384": 16,
                              "resident-32768": 32, "streaming": 64})

    def test_256k_scalar_key_max_build(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.csv"
            self.write_trace(path, "index_scores_prefill(float*)",
                             prompt_tokens=262144, layers=1, split_keymax=False)
            result = MODULE.analyze(path, 262144, 2048, 1)
            self.assertEqual(result["key_max_dispatch"], "scalar")
            self.assertEqual(result["expected_calls"]["key_max"], 127)
            self.assertEqual(result["by_prompt_depth"][-1]["selector_mode"],
                             "streaming")

    def test_rejects_wrong_selector_mode_at_256k(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trace.csv"
            self.write_trace(path, "index_scores_prefill(float*)",
                             prompt_tokens=262144, layers=1)
            text = path.read_text()
            text = text.replace("partial_topk<0u, 512u, false, true>",
                                "partial_topk<32768u, 512u, true, true>", 1)
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "expected 1 streaming calls"):
                MODULE.analyze(path, 262144, 2048, 1)

    def test_hash_streams_multiple_blocks(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "large.csv"
            payload = b"saved-trace\n" * 100000
            path.write_bytes(payload)
            self.assertGreater(len(payload), 1024 * 1024)
            self.assertEqual(MODULE.sha256_file(path),
                             hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()
