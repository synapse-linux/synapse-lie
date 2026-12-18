# SPDX-License-Identifier: MIT
"""Counterexamples for pairing one-user controls with cold C8 traces."""
import unittest

from c1_corrected import trace
from c1_corrected_result import compare_parts, first_difference, stopped_trace


def events():
    turn = [(0, 0, 0), (12, 0, 0)]
    for offset in range(0, 8192, 2048):
        turn.extend([(1, offset, 2048), (2, offset+2048, 2048)])
    turn.extend([(13, 8192, 0), (3, 8192, 1), (4, 8192, 0), (11, 8192, 0)])
    return [f"G01_HTTP trace {i} {k} 0 1 1 {p} {s} 0"
            for i, (k, p, s) in enumerate(turn, 1)] + [
                f"G01_CHUNK {i} 0 36 0 46 46" for i in range(2048, 8193, 2048)]


class Matched(unittest.TestCase):
    def test_stop(self):
        lines = events()
        stopped_trace(lines, 0)
        with self.assertRaisesRegex(ValueError, "missing stop"):
            stopped_trace(lines, 1)
        lines[12] = "G01_HTTP trace 13 4 0 1 1 8193 1 0"
        with self.assertRaisesRegex(ValueError, "AR cursor"):
            stopped_trace(lines, 0)

    def test_trace(self):
        self.assertEqual(len(trace(events())), 4)
        for index, reason in [(3, "cold interval"), (5, "chunk order"), (6, "foreign row")]:
            lines = events()
            if index == 3:
                lines[index] = "G01_HTTP trace 4 3 0 1 1 2048 1 0"
            elif index == 5:
                lines[index] = "G01_HTTP trace 6 2 0 1 1 2048 2048 0"
            else:
                lines[index] = "G01_HTTP trace 7 1 0 1 2 4096 2048 0"
            with self.assertRaisesRegex(ValueError, reason):
                trace(lines)

    def test_input_and_shape(self):
        a = {(i, 0): ((1,), str(i)) for i in range(128)}
        b = a.copy()
        self.assertEqual(compare_parts(a, b, "1"), [])
        b[2, 0] = ((1,), "changed")
        self.assertEqual(compare_parts(a, b, "1"), [[2, 0]])
        with self.assertRaisesRegex(ValueError, "physical input"):
            compare_parts(a, b, "wrong")
        b[2, 0] = ((2,), "2")
        with self.assertRaisesRegex(ValueError, "layout"):
            compare_parts(a, b, "1")

    def test_prefix_and_truncation(self):
        self.assertIsNone(first_difference([1, 2], [1, 2]))
        for other in ([1, 3], [1]):
            self.assertEqual(first_difference([1, 2], other), 2)
            self.assertEqual(first_difference(other, [1, 2]), 2)
