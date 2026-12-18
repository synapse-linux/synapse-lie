# SPDX-License-Identifier: MIT
"""Counterexamples for kernel attribution. No model or device access."""
import unittest

import c8_full_target as full


def row(i, ns, start, name="GdnKernel", stream="1"):
    return i, name, 4096, ns, start, stream


class FullTarget(unittest.TestCase):
    def test_overlap_and_gaps_are_per_invocation(self):
        block = [row(1, 10, 0), row(2, 1, 3), row(3, 5, 9), row(4, 3, 18)]
        data = full.attribution([block]*76)
        self.assertEqual(data["positions"], 1216)
        self.assertEqual(data["kernel_ns"], 19*76)
        self.assertEqual(data["covered_ns"], 17*76)
        self.assertEqual(data["overlap_ns"], 2*76)
        self.assertEqual(data["gap_ns"], 4*76)
        self.assertEqual(data["families"]["GDN recurrence"]["per_call"]["mean_ns"], 19)
        self.assertEqual(data["families"]["GDN recurrence"]["dispatch"]["p95_ns"], 10)

    def test_bad_trace(self):
        for other in (row(2, 3, 2), row(2, 0, 9), row(2, 3, 9, "unclassified"),
                      row(2, 3, 9, stream="2")):
            with self.assertRaises(ValueError):
                full.groups([row(1, 5, 4), other])
        with self.assertRaisesRegex(ValueError, "target count"):
            full.attribution([[row(1, 5, 4)]]*75)

    def test_width_alone_is_insufficient(self):
        embed = row(1, 5, 4, "EmbedKernel")
        for marker in (full.stages.DRAFT, "MtpHiddenVec4Kernel", "GdnKernel"):
            with self.assertRaises(ValueError):
                list(full.blocks([embed, row(2, 1, 11, marker)]))

    def test_down_requires_adjacent_halves(self):
        block = [(i, "HcPairDownKernel", 320*512, 8, i*10, "1") for i in range(194)]
        data = full.hc_pairs([block])
        self.assertEqual(data["positive_gap_ns"], 2*97)
        self.assertEqual(data["first"]["count"], 97)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            full.hc_pairs([block[:1]+[row(1, 1, 9)]+block[1:]])
