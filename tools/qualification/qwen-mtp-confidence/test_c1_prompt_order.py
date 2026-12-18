# SPDX-License-Identifier: MIT
"""Negative and weighting controls for the Q4 order reversal."""
import unittest
from c1_prompt_order import ORDER, stats
from c1_ar_native import between


class OrderTest(unittest.TestCase):
    def setUp(self):
        def jobs(i):
            return [dict(warmup=j == 0, pp=v, tg=v) for j, v in enumerate([99, 10*i, 9*i, 1])]
        self.rows = [dict(mode=m, jobs=jobs(i)) for i, m in enumerate(ORDER, 1)]

    def test_bound_excludes_late_decode_but_keeps_straddling_polls(self):
        # Latest submission is 30. Latest first token is 80.
        polls = [[0, size, count, 0, 0, 1, t, t + 3]
                 for size, count, t in ((1, 0, 10), (2, 2, 32), (2, 7, 42),
                                        (2, 8, 79), (2, 12, 84), (3, 30, 127))]
        bounds = between(polls, 2, 3, dict(total_ns=100, first_token_ns=50), bound_first=True)
        self.assertEqual(bounds["pre_token_read_floor"], 5)
        self.assertEqual(bounds["pre_token_read_ceiling"], 12)
        self.assertEqual(bounds["turn_read_ceiling"], 30)

    def test_equal_process_weight_excludes_only_warmups(self):
        self.assertEqual(stats(self.rows)["ar"]["pp"],
                         dict(median=22.5, per_process=[9, 36], first=25, later=5))

    def test_reject_omitted_slow_request(self):
        self.rows[0]["jobs"].pop()
        with self.assertRaises(ValueError):
            stats(self.rows)

    def test_reject_changed_warmup_or_order(self):
        with self.assertRaises(ValueError):
            stats(self.rows[1:] + self.rows[:1])
        self.rows[0]["jobs"][1]["warmup"] = True
        with self.assertRaises(ValueError):
            stats(self.rows)
