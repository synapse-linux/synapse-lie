# SPDX-License-Identifier: MIT
"""CPU log fixtures only."""
import unittest

from analyze import analyze, CUTOFF
from report import frozen_layout


def score(i, local, physical, bits):
    return f"G01_CONFIDENCE 2 {i} 8192 99328 {local} {physical} {bits}"


def event(i, token, keep, group=1, n=2):
    return (f"G01_DRAFT {group} {n} {i} {2*i} {i} 8192 2 {keep} 100 {token} "
            f"{token if keep == 2 else 123} 1 1 1 1 0 0 0 1 0 1 2 3")


class TestConfidence(unittest.TestCase):
    def setUp(self):
        self.lines = [score(0, 4, 4, CUTOFF-1), score(1, 98304, 100000, CUTOFF),
                      event(0, 4, 1), event(1, 100000, 2)]

    def test_strict_threshold_and_scalar(self):
        data = analyze("\n".join(self.lines + [event(0, 4, 2, 2, 1)]))
        self.assertEqual(data["table_lookups"], 1)
        self.assertEqual(data["below_rejected"], 1)
        self.assertEqual(data["below_accepted"], 0)
        self.assertEqual(data["unscored_accepted"], 1)
        self.assertEqual(data["bins"][3]["accepted"], 1)
        self.lines[1] = score(1, 98304, 100000, CUTOFF-1)
        data = analyze("\n".join(self.lines))
        self.assertEqual(data["groups"]["all_below"], 1)
        self.assertEqual(data["below_accepted"], 1)

    def test_eight_position_boundary(self):
        sizes = (8, 5, 5, 4)
        lines = []
        for g, n in enumerate(sizes, start=1):
            low = 2 if g == 2 else 1
            lines.extend(score(i, i, i, CUTOFF - int(i < low)) for i in range(n))
            lines.extend(event(i, i, 1, g, n) for i in range(n))
        layout = frozen_layout(lines, {"full_groups": 1})
        self.assertEqual(layout["full_widths"], {"16": 1})
        self.assertEqual(layout["full_widths_after_cut"], {"15": 1})
        self.assertEqual(layout["all_groups_over_eight"], 3)
        self.assertEqual(layout["all_groups_moved_to_eight_or_fewer"], 1)

    def test_bad_rows(self):
        for bad in ["", score(0, 5, 4, CUTOFF), score(0, 4, 5, CUTOFF),
                    score(0, 4, 4, 0), score(0, 4, 4, 0x7FC00000),
                    score(1, 4, 4, CUTOFF), score(0, 99328, 4, CUTOFF),
                    self.lines[0].replace("8192", "8193")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze("\n".join([bad] + self.lines[1:]))
        with self.assertRaises(ValueError):
            analyze("\n".join(self.lines + self.lines[:2]))


if __name__ == "__main__":
    unittest.main()
