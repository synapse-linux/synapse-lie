# SPDX-License-Identifier: MIT
import unittest

from c1_ar_lookahead import early_reads, screen
from c1_ar_steady import compare, summarize


class PairedGate(unittest.TestCase):
    def setUp(self):
        self.base = [dict(pp=100, tg=100) for _ in range(4)]
        self.fast = [dict(pp=101, tg=100) for _ in range(4)]

    def test_slow_launch_cannot_be_dropped(self):
        self.assertTrue(screen(self.base, self.fast)["passed"])
        self.fast[0]["pp"] = 70
        gate = screen(self.base, self.fast)
        self.assertEqual(gate["pp_wins"], 3)
        self.assertFalse(gate["passed"])
        with self.assertRaises(ValueError):
            screen(self.base[1:], self.fast[1:])

    def test_both_decode_guards(self):
        self.fast[0]["tg"] = 98
        self.assertFalse(screen(self.base, self.fast)["passed"])
        for row in self.fast:
            row["tg"] = 99.3
        self.assertFalse(screen(self.base, self.fast)["passed"])

    def test_poll_order_and_bounds(self):
        samples = [[0, 0 if i == 0 else 128, i * 10, 0, 0, 0, i * 5, i * 5 + 1]
                   for i in range(6)]
        self.assertEqual(early_reads(samples, 128, 21), 10)
        self.assertIsNone(early_reads(samples, 128, 16))
        with self.assertRaises(ValueError):
            early_reads(samples[::-1], 128, 21)

    def test_warmup_kept_but_excluded_from_process_median(self):
        times = [[99, 90], [1, 2], [3, 4], [2, 3]]
        result = summarize(times)
        self.assertEqual(result["ns"], times)
        self.assertEqual(result["pp"], 2048e9 / 2)
        self.assertEqual(result["tg"], 128e9 / 3)
        with self.assertRaises(ValueError):
            summarize(times[1:])

    def test_warmed_arms_require_both_orders(self):
        samples = dict(base=self.base[:2], trial=self.fast[:2], native=self.base[:2])
        self.assertTrue(compare(samples)["passed"])
        self.fast[1]["pp"] = 100
        self.assertFalse(compare(samples)["passed"])
        samples["native"].pop()
        with self.assertRaises(ValueError):
            compare(samples)


if __name__ == "__main__":
    unittest.main()
