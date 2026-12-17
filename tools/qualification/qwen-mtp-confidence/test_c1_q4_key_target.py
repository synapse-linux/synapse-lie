# SPDX-License-Identifier: MIT
"""Preserve first use and paired timings without inventing causal I/O evidence."""
import unittest

from c1_q4_key_auto import compare_results
from c1_q4_key_target import io_summary, pairs
from c1_hc_start import read_frontier
from test_c1_hc_start import marks


class Q4KeyChecks(unittest.TestCase):
    def test_compare_to_explicit_build(self):
        baseline = dict(process_order=["control", "candidate"], tokens_sha256="prompt",
                        dense_prefill=[1], frontiers={"ar-base": "AR", "ar-trial": "AR",
                                                       "mtp-base": "MTP"}, hc=[0, 0, 0])
        compare_results(dict(baseline, runs=["new clocks"]), baseline)
        for key in baseline:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_results(dict(baseline, **{key: None}), baseline)
        altered = dict(baseline["frontiers"], **{"mtp-base": "AR"})
        with self.assertRaises(ValueError):
            compare_results(dict(baseline, frontiers=altered), baseline)

    def test_bounds_and_first_use(self):
        bounds = [dict(pre_token_read_floor=x, turn_read_ceiling=y)
                  for x, y in [(10, 90), (0, 0), (0, 17), (2, 4)]]
        self.assertEqual(io_summary(bounds), dict(first_floor=10, first_ceiling=90,
                         measured_nonzero=2, measured_floor=2, measured_ceiling=21))
        with self.assertRaises(ValueError):
            io_summary(bounds[1:])
        bounds[2]["turn_read_ceiling"] = -1
        with self.assertRaises(ValueError):
            io_summary(bounds)

    def test_median_of_sums(self):
        series = [[2048000000, 9000000], [1, 50], [100, 1], [6, 9]]
        runs = {f"timing-q4-ar-{arm}-{suffix}": dict(ns=series)
                for arm in ("base", "trial") for suffix in "abcd"}
        self.assertEqual(pairs(runs), [dict(first_pp=[1000, 1000], measured_ms=[51e-6, 51e-6])] * 4)
        series.pop()
        with self.assertRaises(ValueError):
            pairs(runs)

    def test_do_not_assume_q2_resume(self):
        lines = marks(False)
        lines[-1] = lines[-1].replace("0 46 46", "0 0 0")
        self.assertEqual(read_frontier(lines, 135)["calls"], [0, 0, 0])
        for rows in (lines[1:], lines + lines[-1:], lines[:-1] + [lines[-1].replace("0 0 0", "0 -1 0")]):
            with self.assertRaises(ValueError):
                read_frontier(rows, 135)
