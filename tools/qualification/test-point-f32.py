#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline checks for the Point dispatch audit. No device or model required."""
from pathlib import Path
import runpy
import unittest

replay = runpy.run_path(str(Path(__file__).with_name("report-g01-point-ud.py")))
groups = replay["count_groups"]


class PointCounts(unittest.TestCase):
    def setUp(self):
        self.lines = [f"G01_POINT_HOST group={i}" for i in range(1, 10)]
        self.lines.insert(1, "point=0 depth=0 users=1 warmup=0 output=128 completed")
        self.lines.extend(["point=1 depth=0 users=8 warmup=0 output=128 completed",
                           "G01_POINT_HOST total=108"])

    def test_selected(self):
        self.assertEqual(groups(["runtime diagnostic"] + self.lines), {"C1": 12, "C8": 96})

    def test_missing_and_duplicate(self):
        for i, line in enumerate(self.lines):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    groups(self.lines[:i] + self.lines[i+1:])
                with self.assertRaises(ValueError):
                    groups(self.lines[:i] + [line] + self.lines[i:])

    def test_wrong_boundary(self):
        self.lines[1], self.lines[2] = self.lines[2], self.lines[1]
        with self.assertRaises(ValueError):
            groups(self.lines)

    def test_wrong_width(self):
        self.lines[1] = self.lines[1].replace("users=1", "users=8")
        with self.assertRaises(ValueError):
            groups(self.lines)

    def test_incomplete_group(self):
        self.lines[-1] = "G01_POINT_HOST total=107"
        with self.assertRaises(ValueError):
            groups(self.lines)


if __name__ == "__main__":
    unittest.main()
