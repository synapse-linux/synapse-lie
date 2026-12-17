# SPDX-License-Identifier: MIT
import unittest

from c1_ar_lookahead import early_reads, screen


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


if __name__ == "__main__":
    unittest.main()
