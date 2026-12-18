# SPDX-License-Identifier: MIT
"""Counterexamples for equal-work timing and the predeclared Q2 paired gates."""
from unittest import TestCase

from c1_q2_timing32 import compare, ORDER, rates, SPLIT, table


def walks():
    return [dict(prefill_ns=[1000]*6 + [1000 if arm == "control" else 980]*10,
                 decode_ns=[2000]*16) for arm in ORDER]


class PairedTiming(TestCase):
    def test_equal_work_clock_includes_slow_increment(self):
        rows = walks()
        rows[0]["prefill_ns"][-1] = 10000
        self.assertAlmostEqual(rates(rows, "pp", SPLIT, 16)[0], 20480e9/19000)
        self.assertEqual(rates(rows, "pp", 0, SPLIT)[0], 2048e6)
        self.assertEqual(rates(rows, "tg", SPLIT, 16)[0], 128e9/2000)
        self.assertFalse(compare(rows, ORDER)["pp"]["passed"])

    def test_control_spread_can_exceed_unanimous_gain(self):
        rows = walks()
        rows[0]["prefill_ns"][6:] = [1060]*10
        result = compare(rows, ORDER)["pp"]
        self.assertTrue(all(d > 0 for d in result["paired_pct"]))
        self.assertFalse(result["passed"])

    def test_both_orders_and_three_pairs_required(self):
        rows = walks()
        rows[2]["prefill_ns"][6:] = [1050]*10
        result = compare(rows, ORDER)["pp"]
        self.assertGreater(result["ab_pct"], 0)
        self.assertLess(result["ba_pct"], 0)
        self.assertFalse(result["passed"])
        for i in (1, 2):
            rows[i]["prefill_ns"][6:] = [1001]*10
        result = compare(rows, ORDER)["pp"]
        self.assertGreater(min(result["ab_pct"], result["ba_pct"]), 0)
        self.assertFalse(result["passed"])

    def test_unchanged_control_shift_in_either_direction(self):
        for early in (950, 1050):
            rows = walks()
            for row, arm in zip(rows, ORDER, strict=True):
                if arm == "extended":
                    row["prefill_ns"][:6] = [early]*6
            result = compare(rows, ORDER)
            self.assertFalse(result["pp"]["passed"])
            self.assertTrue(result["tg"]["passed"])

    def test_tg_separate_limits_preserve_pp(self):
        for affected, ns in (([1], 2050), ([1, 2, 4], 2030)):
            rows = walks()
            for i in affected:
                rows[i]["decode_ns"][6:] = [ns]*10
            result = compare(rows, ORDER)
            self.assertTrue(result["pp"]["passed"])
            self.assertFalse(result["tg"]["passed"])

    def test_reject_incomplete_reordered_or_invalid_clocks(self):
        rows = walks()
        with self.assertRaises(ValueError):
            compare(rows, ORDER[1:]+ORDER[:1])
        with self.assertRaises(ValueError):
            compare(rows[:-1], ORDER)
        for clocks in ([1]*15, [1]*15 + [0], [1]*15 + [float("nan")]):
            rows[-1]["decode_ns"] = clocks
            with self.assertRaises(ValueError):
                compare(rows, ORDER)

    def test_depths_and_pooled_medians(self):
        samples = walks()
        result = compare(samples, ORDER)
        self.assertTrue(result["pp"]["passed"] and result["tg"]["passed"])
        text = table(dict(samples=samples))
        self.assertEqual(len(text.splitlines()), 20)
        self.assertIn("| 2K–12K |", text)
        self.assertIn("| 32,768 |", text)
        self.assertIn("| 14K–32K | 2048000000.00 | 2089795918.37 | +2.041% |", text)
