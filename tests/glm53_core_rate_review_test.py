#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check rate review against a retained GPU JSONL and noncanonical variants."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "glm53_core_rate_review", ROOT / "tools/glm53-core-rate-review.py")
REVIEW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REVIEW)
BENCH = ROOT / "evidence/glm53-lossless-rate-157-r3-remote/core-lossless-head64.jsonl"
INPUT = ROOT / "evidence/glm53-existing-bench-input-16384-r1/physical-ids.json"


class CoreRateReviewTest(unittest.TestCase):
    def test_saved_16k_rate_reconstructed(self):
        result = REVIEW.review(BENCH, INPUT, 16384, 32768)
        self.assertAlmostEqual(result["prefill_tps"], 284.971193, places=6)
        self.assertAlmostEqual(result["decode_tps"], 11.888553, places=6)
        self.assertEqual(result["output_tokens"], 128)
        self.assertEqual(result["output_ids_sha256"],
                         "865801e404d9793cd5dadba250fa557bc4e69827a4bd51244689d416a0dcf06e")

    def test_early_stop_or_changed_input_is_rejected(self):
        original = [json.loads(x) for x in BENCH.read_text().splitlines()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.jsonl"
            for edit in ("stop", "input", "cache", "timer"):
                with self.subTest(edit=edit):
                    rows = copy.deepcopy(original)
                    if edit == "stop":
                        rows[3]["output_tokens"] = 127
                        rows[3]["output_ids"].pop()
                        rows[3]["finish"] = "stop"
                        rows[4]["output_tokens"] = 127
                    elif edit == "input":
                        rows[2]["physical_ids"][0] += 1
                        rows[2]["physical_ids_sha256"] = REVIEW.ids_hash(
                            rows[2]["physical_ids"])
                    elif edit == "cache":
                        rows[3]["cached_tokens"] = 1
                    else:
                        rows[3]["prefill_ns"] = 0
                    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
                    with self.assertRaises(ValueError):
                        REVIEW.review(path, INPUT, 16384, 32768)

    def test_4096_chunk_is_reviewed_without_assuming_2048(self):
        rows = [json.loads(x) for x in BENCH.read_text().splitlines()]
        rows[0]["prefill_chunk"] = 4096
        rows[3]["prefill_calls"] = 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.jsonl"
            path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
            result = REVIEW.review(path, INPUT, 16384, 32768,
                                   chunk_tokens=4096)
            self.assertEqual(result["prefill_chunk"], 4096)
            self.assertEqual(result["prompt_tokens"], 16384)

    def test_invalid_chunk_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            REVIEW.review(BENCH, INPUT, 16384, 32768, chunk_tokens=3000)


if __name__ == "__main__":
    unittest.main()
