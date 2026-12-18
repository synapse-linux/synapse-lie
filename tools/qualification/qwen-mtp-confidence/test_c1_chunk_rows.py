# SPDX-License-Identifier: MIT
import math
import struct
import unittest

from c1_chunk_rows import COMMON, EXTRA, compare, errors, samples


def fixture(chunk, mode="ar", ffn=True):
    lines = []
    for base in range(0, 2048, chunk):
        for layer in (0, 1):
            for name, width in (COMMON if layer else COMMON | EXTRA).items():
                if name == "ffn" and not ffn:
                    continue
                size = 2 if name == "gdn" else 4
                for pos in range(base, base+chunk, 64):
                    digest = f"{pos+1:064x}"
                    lines.append(f"G01_SPAN {layer} {name} {pos} {width} {size} {digest}")
                if mode == "ar" and layer == 0 and name not in ("input", "routes"):
                    for i in (0, 2047):
                        if base <= i < base+chunk:
                            lines.append(f"G01_VECTOR 0 {name} {i} {width} {size} " + "00"*size*width)
        lines.append(f"G01_CHUNK {base+chunk} 0")
    return lines


class ActivationTests(unittest.TestCase):
    def test_positions_and_absent_ffn(self):
        a = samples(fixture(2048, ffn=False), "ar", 2048)
        b = samples(fixture(512), "ar", 512)
        self.assertEqual(samples(fixture(512, "mtp"), "mtp", 512)[0], b[0])
        b[0][1, "conv", 512] = "f"*64
        report = compare(a, b)
        self.assertEqual(report["0.block_scratch"], {"absent_chunk": 2048})
        self.assertEqual(report["1.conv"], {"changed_spans": 1, "first_span": 512})
        self.assertEqual(report["0.gdn"]["2047"]["max_abs"], 0)

    def test_reject_incomplete_or_wrong_capture(self):
        lines = fixture(512)
        last_span = next(s for s in lines if s.startswith("G01_SPAN 1 input 1984 "))
        for broken in (lines[1:], [lines[0]] + lines, [last_span] + lines,
                       [lines[0].replace("10240", "10241")] + lines[1:],
                       [x for x in lines if not x.startswith("G01_VECTOR 0 conv")]):
            with self.assertRaises(ValueError):
                samples(broken, "ar", 512)

    def test_detect_single_word_and_require_matching_span(self):
        whole = samples(fixture(2048), "ar", 2048)
        split = samples(fixture(512), "ar", 512)
        key = ("gdn", 2047)
        split[1][key] = split[1][key][:-2] + struct.pack("<e", -0.5)
        with self.assertRaises(ValueError):
            compare(whole, split)
        split[0][0, "gdn", 1984] = "f"*64
        stats = compare(whole, split)["0.gdn"]["2047"]
        self.assertEqual(stats["changed"], 1)
        self.assertEqual(stats["max_abs"], 0.5)
        self.assertAlmostEqual(stats["rms"], 0.5/math.sqrt(6144))

    def test_word_contract(self):
        zero = bytes(4)
        self.assertEqual(errors(zero, struct.pack("<f", -0.), 4)["changed"], 1)
        for v in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                errors(zero, struct.pack("<f", v), 4)
        with self.assertRaises(ValueError):
            errors(zero, bytes(3), 4)

    def test_retained_projection_is_not_an_iq2_expert_output(self):
        from c1_chunk_rows import label_scratch
        pair = samples(fixture(2048), "ar", 2048)
        spans, vectors = label_scratch(pair, "q2")
        self.assertNotIn((0, "ffn", 0), spans)
        self.assertNotIn(("ffn", 2047), vectors)
        pair[0][0, "ffn", 0] = "f"*64
        with self.assertRaises(ValueError):
            label_scratch(pair, "q2")
