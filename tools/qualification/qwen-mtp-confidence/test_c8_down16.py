# SPDX-License-Identifier: MIT
"""Negative controls for eight users with 16 and 15 verifier positions."""
import unittest

from c8_down16 import check_launches, layer


class Down16(unittest.TestCase):
    def events(self, width, joined):
        return [("EmbedKernel", (4096, 1, 1)), ("MtpAddEmbeddingVec4Kernel", (1, 1, 1)),
                ("EmbedKernel", (width*256, 1, 1))] + layer(width, joined)*48

    def audit(self, events, width=16, joined=True):
        names = {i: k for i, (k, _) in enumerate(events)}
        rows = [(i, *grid, 1, 1, 1) for i, (_, grid) in enumerate(events)]
        return check_launches(rows, names, width, joined)

    def test_control_and_candidate(self):
        for width, joined, downs in ((16, False, 96), (16, True, 48),
                                     (15, False, 96), (15, True, 96)):
            with self.subTest(width=width, joined=joined):
                counts = self.audit(self.events(width, joined), width, joined)
                self.assertEqual(counts["Q2DownRowsKernel"], downs)
                self.assertEqual(counts["MoeEpilogueKernel"], 96)
                self.assertEqual(counts["quantize_q8_1"], 48+downs)
                self.assertEqual(counts["Iq2CrossSliceGate"], 48)

    def test_no_fallback_or_tail_promotion(self):
        with self.assertRaises(ValueError):
            self.audit(self.events(16, False))
        with self.assertRaises(ValueError):
            self.audit(self.events(15, True)[:3] + layer(16, True)*48, 15)

    def test_wrong_grid_or_missing_epilogue(self):
        events = self.events(16, True)
        with self.assertRaises(ValueError):
            self.audit(events[:-1])
        events[6] = ("Q2DownRowsKernel", (20480, 8, 10))
        with self.assertRaises(ValueError):
            self.audit(events)

    def test_wrong_phase(self):
        events = self.events(16, True)
        for other in (events[1:], events[:2]+events[3:], events[:2]+[events[6]]+events[2:],
                      events+[events[1]], events[0:1]+events[2:]):
            with self.assertRaises(ValueError):
                self.audit(other)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            layer(14, True)


if __name__ == "__main__":
    unittest.main()
