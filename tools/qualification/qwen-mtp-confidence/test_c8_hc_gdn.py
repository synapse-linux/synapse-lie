# SPDX-License-Identifier: MIT
import copy
import unittest

import c8_gdn_recovery as gdn
import c8_hc_gdn as hc
from test_c8_gdn_recovery import fixture


def trials():
    by_mode = dict(zip(gdn.ORDER, fixture(), strict=True))
    return [dict(copy.deepcopy(by_mode[mode]), name=name)
            for mode, name in zip(hc.ORDER, hc.NAMES, strict=True)]


def block(width):
    group = ["SiluScaleKernel", hc.PACKED]
    if width < 16:
        group.append("SmallGemmKernel")
    group.append("HcMixEpilogueKernel")
    return [(i, leaf, 327680, 3, 10*i, 1) for i, leaf in enumerate(group*97)]


class PackedHC(unittest.TestCase):
    def test_equal_output_cohort_normalization(self):
        result = gdn.summarize(trials(), hc.NAMES, hc.ORDER)
        self.assertEqual(result["matched"], 88)
        self.assertTrue(result["further_validation"])
        self.assertEqual(result["groups"]["on"]["decode"]["ns"], [110]*4)
        cost = result["cost"]["on"]
        self.assertEqual(cost["ar"]["dispatches"], 256)
        self.assertEqual(cost["mtp"]["dispatches"], 396)
        self.assertAlmostEqual(cost["break_even_ms"]*1e6, 100/99)
        self.assertAlmostEqual(cost["tg_gain_pct"], 100*(100/110-1))
        self.assertAlmostEqual(cost["per_cohort_extra_ms"]*1e6, 10)
        self.assertIn("MTP HC packed", hc.table(result))

    def test_every_adjacent_pair_must_improve(self):
        for i, mode in enumerate(hc.ORDER):
            if mode != "on":
                continue
            data = trials()
            data[i]["ns"]["decode"] = 131
            result = gdn.summarize(data, hc.NAMES, hc.ORDER)
            self.assertGreater(result["effects"]["decode"]["median_pct"], 1.83)
            self.assertFalse(result["further_validation"])

    def test_only_hc_up_changes_in_measured_mtp(self):
        a, b = hc.flags("off"), hc.flags("on")
        self.assertEqual(dict(a, **{hc.FLAG: "1"}), b)
        self.assertEqual(a[gdn.PAIR], "1")
        self.assertEqual(a[gdn.WITNESS], "0")
        self.assertEqual(hc.flags("witness")[gdn.WITNESS], "1")
        self.assertNotIn(hc.FLAG, hc.flags("ar"))

    def test_wrong_rows_or_stale_controls_fail(self):
        for key, value in (("matching_counts", 7), ("accepted", 329), ("outputs", [0]*8)):
            data = trials()
            data[-2][key] = value
            with self.assertRaises(ValueError):
                gdn.summarize(data, hc.NAMES, hc.ORDER)
        data = trials()
        data[4], data[5] = data[5], data[4]
        with self.assertRaises(ValueError):
            gdn.summarize(data, hc.NAMES, hc.ORDER)

    def test_generic_tail_at_the_correct_width(self):
        for width in range(9, 17):
            tails = {}
            hc.projections(block(width), width, tails)
            self.assertEqual(len(tails), 0 if width == 16 else 97)
            self.assertTrue(all(v == (width-8, "false", 1) for v in tails.values()))

    def test_partial_or_misplaced_dispatch_is_rejected(self):
        broken = block(16)
        broken[1] = (*broken[1][:-1], 2)
        for data in (broken, block(15), block(16)[3:], block(16)[:-1]):
            with self.assertRaises(ValueError):
                hc.projections(data, 16, {})
