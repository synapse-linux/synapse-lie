# SPDX-License-Identifier: MIT
"""CPU-only fixtures for forced-history comparisons and route separation."""
import math
import unittest

import matched_review as m
from matched_result import compare_free, paired, verify_calls


def row(j=0):
    return [2048, j, 11, 198, -1.0, 0.0, 2.0, -1.0, -2.0, -3.0, "a"*64]


class Matched(unittest.TestCase):
    def test_loss_before_forcing(self):
        base, trial = row(), row()
        trial[3] = 11
        trial[4] = trial[7] = 0.0
        trial[10] = "b"*64
        for item in (base, trial):
            m.validate_score(item, 2048, 0, 11)
        summary = paired([base], [trial])
        self.assertAlmostEqual(summary["base"]["nll"], math.log(2) + 1)
        self.assertEqual(summary["delta"], -1.0)
        self.assertEqual(summary["full"]["correct"], 1)
        self.assertEqual(summary["different_best"], 1)
        self.assertEqual(summary["identical_vectors"], 0)

    def test_alignment(self):
        for i in range(3):
            changed = row()
            changed[i] += 1
            with self.assertRaises(ValueError):
                paired([row()], [changed])
        with self.assertRaises(ValueError):
            paired([], [])

    def test_free_history_ends_at_first_different_draw(self):
        old = [0, 0, 198, 198] + [None]*10 + ["a"*64]
        self.assertEqual(compare_free([row(), row(1)], [old, []]), 1)
        old[14] = "b"*64
        with self.assertRaises(ValueError):
            compare_free([row()], [old])

    def test_reject_bad_score(self):
        for i, bad in ((4, math.nan), (6, 0), (7, -2.0), (8, 1.0), (10, "x"*64)):
            changed = row()
            changed[i] = bad
            with self.assertRaises(ValueError):
                m.validate_score(changed, 2048, 0, 11)

    def test_dispatch_components(self):
        both = [36, 47, 96, 0, 0, 0]
        for name, calls in (("wide", [0, 0, 96]), ("panel", [36, 0, 96]),
                            ("hc", [0, 47, 96]), ("base-b", [0, 0, 0]), ("full-a", both[:3])):
            v = [[0]*7 + both for _ in range(4)] + [[0]*7 + calls + [0]*3 for _ in range(5)]
            verify_calls(name, dict(dispatch=v))
            v[5][7] ^= 36
            with self.assertRaises(ValueError):
                verify_calls(name, dict(dispatch=v))

    def test_attribution(self):
        from pathlib import Path
        steps = m.commands(Path("/test"), "q4")
        self.assertEqual([x["name"] for x in steps[1:]], list(m.ORDER))
        for step in steps[1:]:
            self.assertNotIn("--mtp", step["argv"])
            self.assertIn("corpus-walk-core", step["argv"])
            arm, mode = m.variant(step["name"])
            self.assertEqual(step["env"]["G01_TRAJECTORY"], mode)
            self.assertEqual(m.SWITCH in step["env"], arm != "base")
