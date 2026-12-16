# SPDX-License-Identifier: MIT
import unittest

from c1_q4_quad_walk import ARMS, asset, attention, curves, protocol, quad, summary


def point(rate=100):
    return dict(pp=rate, tg=30)


def launches(leaf, width):
    return [dict(Kernel_Name="qwen::"+leaf+"()", Grid_Size_X=width, Grid_Size_Y=2048,
                 Grid_Size_Z=1, Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1)
            for _ in range(12)]


class Q4Walk(unittest.TestCase):
    def test_only_ar_control_disables_quad(self):
        env = {"LIE_BENCH_FORCE_SNAPSHOT": "1"}
        for mode in ("ar", "mtp"):
            for arm in ARMS:
                chosen = protocol(mode, arm, env)
                self.assertEqual(chosen.pop(quad.SWITCH, None),
                                 "0" if (mode, arm) == ("ar", "control") else None)
                self.assertEqual(chosen, env)
                self.assertEqual(asset(mode, arm), "prior" if (mode, arm) == ("mtp", "control") else "bench")
        with self.assertRaises(ValueError):
            protocol("ar", "current", {quad.SWITCH: "1"})
        with self.assertRaises(ValueError):
            asset("ar", "prior")

    def test_only_first_ar_requires_speedup(self):
        unchanged = [[point(), point()] for _ in range(4)]
        self.assertFalse(summary(unchanged, "ar", 0)["timing_pass"])
        self.assertTrue(summary(unchanged, "mtp", 0)["timing_pass"])
        for mode in ("ar", "mtp"):
            for index in range(1, 4):
                self.assertTrue(summary(unchanged, mode, index)["timing_pass"])
        pairs = [[point(), point(108)] for _ in range(4)]
        self.assertTrue(summary(pairs, "ar", 0)["timing_pass"])
        pairs[0][1]["tg"] = 29
        self.assertFalse(summary(pairs, "ar", 0)["timing_pass"])
        self.assertFalse(summary(pairs, "mtp", 2)["timing_pass"])

    def test_later_loss_and_averaging(self):
        pairs = [dict(control=[point(100), point(200), point(100), point(200)],
                      current=[point(110), point(200), point(100), point(200)]) for _ in range(4)]
        sealed = [dict(pp=[100*(1.1-1)]*4, tg=[0]*4, passed=True)]
        sealed.extend(dict(pp=[0]*4, tg=[0]*4, passed=True) for _ in range(3))
        result = curves(pairs, "ar", sealed)
        self.assertAlmostEqual(result["whole_pp"]["control"][0], 4/.03)
        self.assertTrue(result["timing_pass"])
        pairs[-1]["current"][2] = point(95)
        with self.assertRaisesRegex(ValueError, "independent gate"):
            curves(pairs, "ar", sealed)
        sealed[2].update(pp=[0]*3+[100*(.95-1)], passed=False)
        self.assertFalse(curves(pairs, "ar", sealed)["timing_pass"])

    def test_strict_grid_and_route_checks(self):
        base = launches(quad.TRIPLE["ar"], 2048)
        current = launches(quad.LEAVES["ar"][1], 1536)
        original = dict(launches=12, quad=0, triple=12)
        changed = dict(launches=12, quad=12, triple=0)
        self.assertEqual(attention(base, "ar", "control", 0, original),
                         attention(current, "ar", "current", 0, changed))
        for mode, index in (("ar", 1), ("mtp", 0)):
            with self.assertRaises(ValueError):
                attention(current, mode, "current", index, changed)
        with self.assertRaisesRegex(ValueError, "witness"):
            attention(current, "ar", "current", 0, original)
        current[-1]["Grid_Size_X"] = 2048
        with self.assertRaisesRegex(ValueError, "shape"):
            attention(current, "ar", "current", 0, changed)
