# SPDX-License-Identifier: MIT
"""Negative and accounting fixtures for the depth-two sparse attention comparison."""
import unittest

from c8_sparse_attention import rates
from c8_sparse_mtp import A, ABBA, B, ORDER, compare_service


def samples():
    return [dict(arm=arm, name=f"q2-{arm}-{i}-bench", ns=dict(decode=99_000_000, wall=300_000_000),
                 service_ns=99_000_000, executor_calls=99, accepted=330, drafted=686,
                 calls_by_user=[86]*2+[87]*6) for i, arm in enumerate(ORDER, 1)]


class Costs(unittest.TestCase):
    def setUp(self):
        self.control = [dict(decode=(99 if arm == A else 198)*1_000_000) for arm in ORDER]

    def test_compare_like_selectors(self):
        report = compare_service(samples(), self.control)
        self.assertEqual(report[A]["break_even_ms"], 1)
        self.assertEqual(report[A]["tg_vs_ar_pct"], 0)
        self.assertEqual(report[B]["tg_vs_ar_pct"], 100)
        self.assertEqual(report[B]["calls"], 4*99)
        self.assertEqual(report[B]["rows"]+report[B]["accepted"], 4*1024)

    def test_changed_draft_or_clocks(self):
        for key in ("service_ns", "accepted", "drafted", "executor_calls"):
            data = samples()
            data[1][key] += 1
            with self.assertRaises(ValueError):
                compare_service(data, self.control)

    def test_wrong_arm_order(self):
        data = samples()
        data[0], data[1] = data[1], data[0]
        with self.assertRaises(ValueError):
            compare_service(data, self.control)
        with self.assertRaises(ValueError):
            rates(data, "decode", ORDER, arms=ABBA)

    def test_second_block_loss(self):
        data = samples()
        for row in data[4:]:
            if row["arm"] == B:
                row["ns"]["decode"] *= 2
        report = rates(data, "decode", ORDER, arms=ABBA)
        self.assertEqual(report["paired_pct"], [0, 0, -50, -50])
        self.assertTrue(report["loss"])


if __name__ == "__main__":
    unittest.main()
