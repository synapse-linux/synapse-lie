# SPDX-License-Identifier: MIT
"""CPU fixtures for matched controls and the original two-order contrast."""
from fractions import Fraction
import unittest

from c8_variation import contrast, distribution, durations, paired


class C8Variation(unittest.TestCase):
    def test_control_scale_retains_an_isolated_slow_observation(self):
        fixed = distribution([100]*8)
        self.assertEqual((fixed["partitions"], fixed["p95_pct"]), (210, 0))
        # A specific observation occurs in half of the 210 partitions.
        values = [100]*7 + [200]
        data = distribution(values)
        self.assertEqual(data, distribution(values[::-1]))
        self.assertEqual(data["median_ns"], 100)
        self.assertEqual(data["mad_ns"], 0)
        self.assertEqual(data["p95_pct"], 40)
        self.assertEqual((data["median_pct"], data["mad_pct"]), (20, 20))
        for bad in ([100]*7, [100]*9, [100]*7+[0]):
            with self.assertRaises(ValueError):
                distribution(bad)

    def test_both_original_orders_measure_candidate_minus_control(self):
        self.assertEqual(contrast(300, 200), Fraction(2, 5))
        self.assertEqual(contrast(200, 300), -contrast(300, 200))
        trials = {key: {"tg": 100} for key in "abcdefgh"}
        trials["b"]["tg"] += 100
        trials["f"]["tg"] += 100
        self.assertEqual(paired(trials, "tg"), dict(ABBA=40, BAAB=-40))

    def test_full_cohort_excludes_ramp_and_drain(self):
        widths = list(range(1, 8)) + [8]*64 + [2]*26
        rows = [dict(width=w, ns=10) for w in widths]
        trial = dict(prefill_ns=400, decode_ns=970, decode_partition=dict(
            calls_before=7, widths=widths, before_ns=70, after_ns=900))
        self.assertEqual(durations(trial, rows),
                         dict(pp=400, tg=970, early=70, late=900, full=640))
        for i, w in [(3, 5), (70, 7), (71, 8)]:
            broken = rows.copy()
            broken[i] = dict(width=w, ns=10)
            with self.assertRaises(ValueError):
                durations(trial, broken)
        rows[6]["ns"] += 1
        rows[7]["ns"] -= 1
        with self.assertRaises(ValueError):
            durations(trial, rows)
