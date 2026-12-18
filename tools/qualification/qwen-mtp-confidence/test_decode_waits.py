# SPDX-License-Identifier: MIT
"""Host checks for owner-only intervals and matched Q4 output ledgers."""
import unittest

from decode_waits import LIMIT, decode_record, ledger_rows, paired, reservations, summarize


class DecodeWaits(unittest.TestCase):
    def test_overlap_with_cpu_and_outer_api_totals(self):
        begin = [1, 3, 10]
        end = [2, 4, 120, 100, 0, [[1, 2049, 1, 0]]]
        stamp = [0, 1, 20, 110, 82, [2, 10, 7], [1, 70, 70]] + [[0, 0, 0]] * 4
        data = decode_record(stamp, 0, begin, end)
        self.assertEqual((data["outside_ns"], data["other_ns"]), (10, 10))
        self.assertEqual(data["cpu_ns"], 82)
        for field, value in ((0, 1), (1, 2), (2, 9), (3, 121), (3, 19), (4, -1),
                             (5, [0, 1, 1]), (5, [1, 8, 7]), (5, [2, 21, 12])):
            broken = stamp.copy()
            broken[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                decode_record(broken, 0, begin, end)

    def test_reservations_cannot_mask_changed_output_or_usable_credit(self):
        end = [[1, 2049, 1, 0]]
        before = [[1, 2048, 6, 0]]
        ref = ledger_rows(before, end)
        self.assertEqual(ref, ledger_rows([[1, 2048, 8, 0]], end))
        self.assertNotEqual(ref, ledger_rows([[1, 2048, 1, 0]], end))
        self.assertNotEqual(ref, ledger_rows(before, [[1, 2050, 2, 0]]))
        for invalid in ([], [[2, 2049, 1, 0]], [[1, 2049, 2, 0]], [[1, 2051, 3, 0]]):
            with self.assertRaises(ValueError):
                ledger_rows(before, invalid)
        with self.assertRaises(ValueError):
            ledger_rows([[1, 2048, 1, 0]], [[1, 2050, 2, 0]])
        data = reservations({"timing": {"a": [{"credits": [6, 1]}]},
                             "probe": {"a": [{"credits": [8, 1]}]}})
        self.assertEqual(data, dict(rows=2, changed=1, min_changed=6, max_changed=8, depth=2))

    def test_excess_is_inclusive_keeps_total_and_missing_clocks(self):
        rows = [dict(ns=100, samples=0) for _ in range(97)]
        rows[7]["ns"] += LIMIT
        rows[8]["ns"] += LIMIT-1
        result = summarize(rows, [100]*97)
        self.assertEqual(result["excess_calls"], [rows[7]])
        self.assertEqual(result["late_ns"], 90*100+2*LIMIT-1)
        self.assertIsNone(result["late_median_sclk_hz"])
        self.assertEqual(result["late_samples"], 0)
        with self.assertRaises(ValueError):
            summarize(rows, [100]*96)

    def test_order_deltas_keep_early_calls_distinct(self):
        series = {key: [dict(ns=100) for _ in range(97)] for key in "abcd"}
        series["b"][6]["ns"] += 50
        series["d"][7]["ns"] += 10
        series["c"][20]["ns"] += 99
        self.assertEqual(paired(series, "ad", "bc"),
                         dict(early_ns=25, late_ns=44.5, median_late_ns=0,
                              positive_late=1, largest_late_index=20, largest_late_ns=49.5))
