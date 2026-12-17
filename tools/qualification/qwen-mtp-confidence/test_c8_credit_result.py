# SPDX-License-Identifier: MIT
"""Strict inequalities declared before the C8 recheck."""
import unittest

from c8_credit_result import screen


class SpeedCriteria(unittest.TestCase):
    def test_separate_criteria(self):
        def accepted(gains=(1, 1, 1, 1), wall=0.1, pp=-0.49):
            return screen({"decode": {"paired_pct": gains},
                           "wall": {"pooled_pct": wall}, "prefill": {"pooled_pct": pp}})

        self.assertTrue(accepted())
        for gains in ((1, 1, 1), (10, 0, 1, 1), (5, 2, -0.01, 2)):
            self.assertFalse(accepted(gains))
        for wall in (-1, 0):
            self.assertFalse(accepted(wall=wall))
        for pp in (-0.5, 0.5, 1):
            self.assertFalse(accepted(pp=pp))
