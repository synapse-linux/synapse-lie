# SPDX-License-Identifier: MIT
"""Disjoint routing costs and shape controls for PP2048."""
from collections import Counter
import unittest

from c1_expert_costs import account, DOWN, PACK, SETUP, UP, SCATTER


def fixture(model):
    names = (SETUP + UP[model] + PACK[model] + DOWN[model]) * 48 + (SCATTER["ar"],) * 12
    resume = "HcMoeHalfResidualResume" if model == "q2" else "Q4DimensionOwnerNextInject"
    names += (resume,) * 46 + ("HcOther",) * 244
    leaves = {k: dict(ns=v, calls=v) for k, v in Counter(names).items()}
    return list(names), dict(by_symbol=leaves, span_ns=len(names)+5, gaps_ns=5)


class ExpertCosts(unittest.TestCase):
    def test_explicit_q2_pack_and_separate_setup(self):
        names, stats = fixture("q2")
        data = account(names, stats, "q2", "ar")
        self.assertEqual(data["expert_ns"], 192)
        self.assertEqual(data["ns"]["setup"], 96)
        self.assertEqual(data["ns"]["packing"], 48)
        self.assertEqual(data["ns"]["hyperconnection"], 290)

    def test_q4_counts_both_down_launches_once(self):
        names, stats = fixture("q4")
        data = account(names, stats, "q4", "ar")
        self.assertEqual(data["ns"]["down"], 96)
        self.assertEqual(data["ns"]["packing"], 0)
        self.assertEqual(data["expert_ns"], 144)

    def test_reject_reorder_mode_or_unreported_extra_work(self):
        names, stats = fixture("q2")
        with self.assertRaises(ValueError):
            account(names, stats, "q2", "mtp")
        names[3], names[4] = names[4], names[3]
        with self.assertRaises(ValueError):
            account(names, stats, "q2", "ar")
        names, stats = fixture("q4")
        stats["by_symbol"]["RoutedUnknown"] = dict(ns=0, calls=1)
        with self.assertRaises(ValueError):
            account(names, stats, "q4", "ar")
