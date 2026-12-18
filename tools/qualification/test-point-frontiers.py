#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline negative controls for Point cross-width scores."""
from pathlib import Path
import runpy
import unittest

review = runpy.run_path(str(Path(__file__).with_name("report-g01-point-ud.py")))
compare = review["compare_frontiers"]


class PointScores(unittest.TestCase):
    def setUp(self):
        self.lines, self.samples = [], []
        for width in (1, 8):
            ids = [2]*128
            if width == 8:
                ids[52] = 3
            self.samples.append(dict(users=width, output_ids=ids, prefill_logits_sha256="a"*64))
            for i in range(53):
                changed = width == 8 and i >= 32
                digest = ("b" if changed else "a")*64
                delta = "4 1 1" if changed else "0 0 0"
                self.lines.append(f"POINT_AR {width} {i} 4 {digest} {ids[i]} {ids[i]} 2 {5-ids[i]} 1 {delta}")
            done = 0 if width == 1 else 128
            self.lines.extend([f"POINT_DONE {width} 128 {done} {done}",
                               f"point={width // 8} depth=0 users={width} warmup=0 output=128 completed"])

    def test_numeric_before_token(self):
        result = compare(self.lines, self.samples)
        self.assertEqual((result["first_logit_change"], result["first_id_change"]), (32, 52))

    def test_bad_rows(self):
        for row, col, value in ((0, 4, "0"*64), (56, 4, "c"*64), (55, 2, "1"), (55, 3, "5"), (87, 4, "a"*64),
                                (87, 7, "nan"), (87, 9, "3"), (87, 10, "0"), (87, 11, "-1"),
                                (87, 12, "0.001"), (87, 6, "3"), (107, 5, "2"), (108, 4, "127")):
            with self.subTest(row=row, col=col, value=value):
                copy = self.lines.copy()
                fields = copy[row].split()
                fields[col] = value
                copy[row] = " ".join(fields)
                with self.assertRaises(ValueError):
                    compare(copy, self.samples)

    def test_early_divergence(self):
        self.samples[1]["output_ids"][51] = 3
        with self.assertRaises(ValueError):
            compare(self.lines, self.samples)

    def test_partial(self):
        with self.assertRaises(ValueError):
            compare(self.lines[:-1], self.samples)


class PointStages(unittest.TestCase):
    def setUp(self):
        self.lines = []
        for width in (1, 8):
            for layer in range(4):
                for sub in (2*layer, 2*layer+1):
                    for key, size in (("norm", 40960), ("mix", 10240)):
                        self.push(width, sub, key, size)
                    if sub % 2:
                        for key, size in (("router", 2052), ("ids", 40), ("weights", 40),
                                          ("experts", 102400), ("shared", 10240)):
                            self.push(width, layer, key, size)
                    for key, size in (("res", 40960), ("block", 10240), ("combined", 40960)):
                        self.push(width, sub, key, size)
            self.lines.append(f"UD_BOUND {width} 96 97 48 48 {int(width == 1)}")

    def push(self, width, index, key, size):
        digest = "a" if (width, index, key) != (8, 2, "experts") else "b"
        self.lines.append(f"UD_STAGE {width} {index} {key} {size} {digest*64}")

    def test_detect(self):
        self.assertEqual(review["compare_stages"](self.lines)["first_change"], [2, "experts"])

    def test_bad_binding(self):
        for row, col, value in ((60, -1, "0"), (121, -1, "1"), (45, 1, "8"),
                                (45, 2, "0"), (8, 3, "weights"), (121, 3, "96"),
                                (9, 4, "8"), (39, 5, "invalid"), (101, 5, "a"*64)):
            with self.subTest(row=row, col=col, value=value):
                copy = self.lines.copy()
                fields = copy[row].split()
                fields[col] = value
                copy[row] = " ".join(fields)
                with self.assertRaises(ValueError):
                    review["compare_stages"](copy)


if __name__ == "__main__":
    unittest.main()
