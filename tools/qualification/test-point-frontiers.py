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

    def test_projection_binding(self):
        stage = review["compare_stages"](self.lines)
        probe = self.lines.copy()
        for u, gate, down in [(1, "a", "a"), (8, "b", "b")]:
            for label, digest, size in (("gate_q8", "a", 2880), ("gate", gate, 25600),
                                        ("down_q8", down, 11520), ("down", down, 102400)):
                probe.append(f"UD_STAGE {u} 2 {label} {size} {digest*64}")
            probe.extend([f"PROJECTION {u} gate 13 2560 640 {u} 10 80 0 {int(u==8)} {int(u==8)}",
                          f"PROJECTION {u} down 8 640 2560 {u*10} 1 32 " + ("1 2560 1" if u == 8 else "0 0 0")])
        compare_vector = review["compare_vector"]
        self.assertEqual(compare_vector(probe, stage)["down"]["changed_blocks"], 1)
        for row, col, value in ((-1, 9, "0"), (-1, 11, "inf"), (-2, 3, "12"),
                                (-1, 9, "201"), (-3, 5, "c"*64), (-6, 4, "90")):
            with self.subTest(row=row, col=col, value=value):
                copy = probe.copy()
                fields = copy[row].split()
                fields[col] = value
                copy[row] = " ".join(fields)
                with self.assertRaises(ValueError):
                    compare_vector(copy, stage)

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


class PointCarry(unittest.TestCase):
    def setUp(self):
        self.lines, self.samples = [], []
        for width in (1, 8):
            self.samples.append(dict(users=width, output_ids=[2]*128, prefill_logits_sha256="a"*64))
            for i in range(128):
                self.lines.append(f"POINT_AR {width} {i} 248320 {'a'*64} 2 2 2 3 1 0 0 0")
            self.lines.append(f"POINT_DONE {width} 128 {128 if width == 8 else 0} {128 if width == 8 else 0}")

    def test_full_history_and_late_error(self):
        score = review["carry_scores"]
        self.assertEqual(score(self.lines, self.samples)["exact_score_pairs"], 128)
        self.lines[-2] = "POINT_AR 8 127 248320 " + "b"*64 + " 2 2 2 3 1 1 1 0.002"
        actual = score(self.lines, self.samples)
        self.assertEqual(actual["first_logit_difference"], 127)
        self.assertIsNone(actual["first_id_difference"])

    def test_incomplete_or_unbound(self):
        for row, col, value in ((-1, 3, "127"), (128, 3, "128"), (127, 2, "126"),
                                (129, 4, "b"*64), (201, 5, "1"), (229, 7, "nan"),
                                (-2, 4, "b"*64), (239, 7, "3"), (10, 11, "-1")):
            with self.subTest(row=row, col=col, value=value):
                copy = self.lines.copy()
                fields = copy[row].split()
                fields[col] = value
                copy[row] = " ".join(fields)
                with self.assertRaises(ValueError):
                    review["carry_scores"](copy, self.samples)


if __name__ == "__main__":
    unittest.main()
