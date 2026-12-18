# SPDX-License-Identifier: MIT
from collections import defaultdict
import unittest

import c8_mixed_head as h


def block(*pairs):
    return [(i, leaf, x, 4, i*10, "0") for i, (leaf, x) in enumerate(pairs, 1)]


class MixedHead(unittest.TestCase):
    def test_device_shape_and_unique_dispatch(self):
        row = dict(Dispatch_Id="17", Kernel_Name="void lie::qwen_hip::vector::mul_mat_vec_q8<8, "
                   "false, 1, false, false, false, 1, false>(", Grid_Size_X="7946240",
                   Workgroup_Size_X="32", Grid_Size_Y="1", Grid_Size_Z="1",
                   Workgroup_Size_Y="1", Workgroup_Size_Z="1", Scratch_Size="0")
        expected = {17: (8, h.FULL*32)}
        h.check_symbols([row], expected)
        for key in ("Dispatch_Id", "Kernel_Name", "Grid_Size_X", "Workgroup_Size_X",
                    "Grid_Size_Y", "Workgroup_Size_Z", "Scratch_Size"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                h.check_symbols([{**row, key: "9"}], expected)
        with self.assertRaises(ValueError):
            h.check_symbols([row], {17: (7, h.FULL*32)})
        with self.assertRaises(ValueError):
            h.check_symbols([row, row], expected)

    def test_mixed_projection_requires_complete_ordered_gathers(self):
        part = dict(head="mixed", decisions=3, gathered=2)
        b = block((h.PACK, 2560), (h.VECTOR, h.FULL*32), (h.GATHER, 1024),
                  (h.GATHER, 1024), (h.ARGMAX, 16384))
        ns = defaultdict(list)
        h.head(b, part, {}, ns)
        self.assertEqual(ns["gather"], [4, 4])
        for bad in (b[1:], b[:2]+b[3:], b[:-1], b[:2]+[(3, h.GATHER, 512, 4, 30, "0")]+b[3:],
                    b[:2]+[(3, h.GATHER, 1024, 4, 30, "1")]+b[3:],
                    b[:2]+[(3, h.GATHER, 1024, 4, 21, "0")]+b[3:]):
            with self.assertRaises(ValueError):
                h.head(bad, part, {}, defaultdict(list))

    def test_table_cost_requires_separate_pack_and_mask(self):
        b = block((h.PACK, 2560), (h.VECTOR, h.PREFIX*32), (h.PACK, 2560),
                  (h.VECTOR, h.TABLE*32), (h.MASK, 1024), (h.ARGMAX, 16384))
        part = dict(head="subset", decisions=1, gathered=0)
        ns = defaultdict(list)
        h.head(b, part, {}, ns)
        self.assertEqual(ns["scalar_table_mask"], [4])
        for i in range(len(b)):
            with self.assertRaises(ValueError):
                h.head(b[:i]+b[i+1:], part, {}, defaultdict(list))

    def test_shared_weights_and_split_scenario(self):
        ns = dict(mixed=[2000], gather=[1, 2], scalar_table_projection=[20, 10, 11],
                  scalar_table_mask=[2], scalar_table_pack=[3], width_3=[2000], width_1=[1900])
        model = h.costs({(3, 2): 1}, ns)
        payload = model["logical_bytes"]
        self.assertEqual(payload["shared_weight_rows"], 248320*2720)
        self.assertEqual(payload["extra_table_weights"], 2*1024*2720)
        self.assertEqual(payload["extra_prefix_if_repeated"], 98304*2720)
        self.assertEqual(payload["avoided_logit_writes"], 2*(248320-99328)*4)
        self.assertEqual(payload["staged_small_prefix_read_write"], 2*98304*8)
        timing = model["scenario_ns"]
        self.assertEqual(timing["remaining_for_prefix_and_suffix"], 1977)
        self.assertEqual(timing["required_projection_saving"], 23)
        self.assertEqual(timing["split_minus_current_at_medians"], 23-60)
        self.assertEqual(timing["additional_pack_if_not_reused"], 6)
        for counts in ({(2, 2): 1}, {(3, 1): 1}, {(8, 2): 1}, {(3, 2): 2}):
            with self.assertRaises(ValueError):
                h.costs(counts, ns)

    def test_wide_target_separates_unaffected_tail(self):
        scale = ("SiluScaleKernel", 2048)
        up = ("SmallGemmKernel", 327680)
        mix = ("HcMixEpilogueKernel", 1024)
        expected, ns = {}, defaultdict(list)
        b = block(*([scale, up, up, mix]*97))
        h.wide_target(b, 15, expected, ns)
        self.assertEqual(expected[2], (8, "true", 1))
        self.assertEqual(expected[3], (7, "false", 1))
        self.assertEqual(len(ns["hc_one_group"]), 97)
        self.assertEqual(len(ns["hc_generic_tail"]), 97)
        with self.assertRaises(ValueError):
            h.wide_target(b, 16, {}, defaultdict(list))
        with self.assertRaises(ValueError):
            h.wide_target(b[:-4], 15, {}, defaultdict(list))
        expected = {}
        h.wide_target(block(*([scale, up, mix]*97)), 16, expected, ns)
        self.assertEqual(expected[2], (8, "true", 2))
        self.assertEqual(len(ns["hc_two_groups"]), 97)

    def test_hc_symbol_checks_column_count_and_grid(self):
        row = dict(Dispatch_Id="2", Kernel_Name="SmallGemmKernel<(lie::qwen_hip::small::"
                   "WeightType)1, 8u, true>(", Grid_Size_X="327680", Grid_Size_Y="2",
                   Workgroup_Size_X="128", Workgroup_Size_Y="1", Workgroup_Size_Z="1",
                   Grid_Size_Z="1", Scratch_Size="0")
        h.check_symbols([row], {}, {2: (8, "true", 2)})
        for expected in ((7, "true", 2), (8, "false", 2), (8, "true", 1)):
            with self.assertRaises(ValueError):
                h.check_symbols([row], {}, {2: expected})

    def test_bad_clock_excludes_both_parts_but_keeps_identity(self):
        up = ("SmallGemmKernel", 327680)
        b = block(*([("SiluScaleKernel", 2048), up, up, ("HcMixEpilogueKernel", 1024)]*97))
        b[2] = (3, up[0], up[1], 4, 22, "0")
        expected, ns = {}, defaultdict(list)
        h.wide_target(b, 9, expected, ns)
        self.assertEqual(len(expected), 194)
        self.assertEqual(ns["hc_excluded_overlap"], [2])
        self.assertEqual(len(ns["hc_one_group"]), 96)
        self.assertEqual(len(ns["hc_generic_tail"]), 96)
        b[2] = (*b[2][:-1], "1")
        with self.assertRaises(ValueError):
            h.wide_target(b, 9, {}, defaultdict(list))

    def test_signed_delta_includes_disappearing_work(self):
        ar = dict(ns={"shared": 7, "ar": 2}, counts={"kernel_ns": 9})
        mtp = dict(ns={"shared": 4, "draft": 3}, counts={"kernel_ns": 7})
        self.assertEqual(h.differences(ar, mtp), {"shared": -3, "ar": -2, "draft": 3})
        ar["counts"]["kernel_ns"] = 8
        with self.assertRaises(ValueError):
            h.differences(ar, mtp)
