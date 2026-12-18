# SPDX-License-Identifier: MIT
"""Disjoint routing costs and shape controls for PP2048."""
from collections import Counter
import unittest

from c1_expert_costs import account, DOWN, PACK, SETUP, UP, SCATTER
from c1_expert_shapes import shapes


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


def dispatch(symbol, x, y):
    return dict(Kernel_Name=symbol, Grid_Size_X=x, Grid_Size_Y=y, Grid_Size_Z=1,
                Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1,
                LDS_Block_Size=1024, VGPR_Count=32, Scratch_Size=0,
                Start_Timestamp=1, End_Timestamp=3)


class ExpertGeometry(unittest.TestCase):
    def test_independent_shapes_and_scale_launch(self):
        rows = [dispatch(UP["q2"][0], 1280, 144), dispatch(UP["q2"][1], 2560, 206),
                dispatch(PACK["q2"][0], 655360, 1), dispatch(DOWN["q2"][0], 5120, 515)] * 48
        out = shapes(rows, "q2", 384)
        self.assertEqual(out["slots"]["gate_up128"]["workgroups"], 144*5*48)
        self.assertEqual(out["slots"]["pack"]["workgroups"], 122880)
        with self.assertRaisesRegex(ValueError, "time mismatch"):
            shapes(rows, "q2", 383)
        rows[2] = dict(rows[2], Grid_Size_Y=2)
        with self.assertRaisesRegex(ValueError, "pack rows"):
            shapes(rows, "q2", 384)

    def test_preserve_q4_split_and_layer_order(self):
        def down(width):
            return DOWN["q4"][0] + f"<(WeightType)39, {width}, true, 32>"
        rows = [dispatch(UP["q4"][0], 2560, 300),
                dispatch(down(128), 5120, 140), dispatch(down(64), 5120, 160)] * 48
        out = shapes(rows, "q4", 288)
        self.assertEqual(out["slots"]["down64"]["y_sum"], 160*48)
        with self.assertRaisesRegex(ValueError, "wrong Q4 down width"):
            shapes([rows[0], rows[2], rows[1]] * 48, "q4", 288)
        rows[0] = dict(rows[0], Grid_Size_Y=301)
        rows[3] = dict(rows[3], Grid_Size_Y=299)
        with self.assertRaisesRegex(ValueError, "mixed tile mismatch"):
            shapes(rows, "q4", 288)
