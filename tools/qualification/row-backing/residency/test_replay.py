# SPDX-License-Identifier: MIT
"""Boundary cases for the direct-wait attribution rule."""
import unittest
from replay import contrast


class WaitShare(unittest.TestCase):
    def share(self, left, right, wa, wb):
        return contrast(*(v*1_000_000 for v in (left, right, wa, wb)), 50)["majority"]

    def test_strict_majority(self):
        self.assertFalse(self.share(200, 300, 10, 60))
        self.assertTrue(self.share(200, 300, 10, 61))

    def test_absolute_floor(self):
        self.assertFalse(self.share(200, 201, 0, 49))
        self.assertTrue(self.share(200, 201, 0, 50))

    def test_direction(self):
        self.assertTrue(self.share(300, 200, 61, 10))
        self.assertFalse(self.share(300, 200, 10, 61))
        self.assertFalse(self.share(200, 300, 100, 10))

    def test_no_slow_arm(self):
        self.assertFalse(self.share(100, 100, 100, 0))

    def test_overlapping_clock(self):
        with self.assertRaises((ValueError, AssertionError)):
            self.share(200, 300, 201, 10)


if __name__ == "__main__":
    unittest.main()
