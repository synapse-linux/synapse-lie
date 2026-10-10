# SPDX-License-Identifier: MIT
"""Focused malformed-record checks for the diagnostic GLM candidate reviewer."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "candidate_depth_review", ROOT / "tools/glm53-candidate-depth-review.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CandidateDepthReviewTest(unittest.TestCase):
    def record(self, layer):
        position = 2048
        live = sum((position + t + 1) // 4 for t in range(2048))
        return {"schema": MODULE.SCHEMA, "position": position, "tokens": 2048,
                "layer": layer, "passing_rows": 512 * 2048,
                "live_rows": live, "min_per_query": 512,
                "max_per_query": 512, "neg_inf_cut_queries": 0,
                "all_passing_queries": 0}

    def check_rows(self, rows, error=None):
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    MODULE.review(path, 4096)
            else:
                return MODULE.review(path, 4096)

    def test_complete_sparse_chunk(self):
        result = self.check_rows([self.record(layer) for layer in MODULE.LAYERS])
        self.assertEqual(result["expected_records"], 11)
        self.assertEqual(result["totals"]["passing_rows"], 11 * 2048 * 512)
        self.assertEqual(result["totals"]["excess_over_rank512_floor"], 0)

    def test_duplicate_and_missing_layer(self):
        rows = [self.record(layer) for layer in MODULE.LAYERS]
        self.check_rows(rows[:-1], "Incomplete")
        self.check_rows(rows + rows[:1], "duplicate")

    def test_wrong_live_rows_or_fallback(self):
        rows = [self.record(layer) for layer in MODULE.LAYERS]
        rows[0]["live_rows"] -= 1
        self.check_rows(rows, "Inconsistent")
        rows[0]["live_rows"] += 1
        rows[0]["neg_inf_cut_queries"] = 1
        self.check_rows(rows, "Inconsistent")


if __name__ == "__main__":
    unittest.main()
