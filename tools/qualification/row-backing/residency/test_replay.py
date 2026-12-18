# SPDX-License-Identifier: MIT
"""Boundary cases for the direct-wait attribution rule."""
import unittest
from replay import contrast
from index_waits import contrasts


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

    def test_matched_and_repeat_effects_are_distinct(self):
        runs = {}
        for mode, factor in (("ar", 1), ("mtp", 2)):
            for arm, layout in (("control", 0), ("current", 100)):
                for letter, repeat in (("a", 0), ("b", 50)):
                    wait = factor * (layout + repeat) * 1_000_000
                    point = dict(pp_ns=wait+500_000_000, pp=dict(wait_ns=wait),
                                 tg_ns=900_000_000-wait, tg_reads=dict(exposed=0, cold=0))
                    runs[f"{mode}-{arm}-{letter}"] = [point]*4
        result = contrasts(runs)
        self.assertEqual(len(result), 8)
        for mode, factor in (("ar", 1), ("mtp", 2)):
            for key, delta in (("a", 100), ("b", 100), ("control", 50), ("current", 50)):
                for row in result[f"{mode} {key}"]:
                    self.assertEqual(row["pp"]["elapsed_ns"], factor * delta * 1_000_000)
                    self.assertTrue(row["pp"]["majority"])
                    self.assertFalse(row["tg"]["majority"])
        runs["ar-control-a"] = runs["ar-control-a"][:3]
        with self.assertRaises((ValueError, AssertionError)):
            contrasts(runs)


if __name__ == "__main__":
    unittest.main()
