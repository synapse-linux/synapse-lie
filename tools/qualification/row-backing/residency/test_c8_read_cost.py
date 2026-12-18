# SPDX-License-Identifier: MIT
import unittest

import c8_read_cost as cost


class C8Pages(unittest.TestCase):
    def test_histories_are_disjoint(self):
        g = cost.g
        prefix = list(range(1, g.CHUNK + 1))
        normal = list(cost.slices(prefix*8))
        self.assertEqual(normal[1:], normal[:1]*7)
        other = list(cost.slices([42]*g.CHUNK + prefix*7))
        self.assertEqual(normal[1:], other[1:])
        self.assertNotEqual(other[0], normal[0])
        report = cost.footprint(prefix*8, sorted(normal[0][0]))
        self.assertEqual(report["unique_pages"], len(normal[0][1]))
        self.assertEqual(report["blocks"][1]["earlier"], report["unique_pages"])

    def test_short_input(self):
        with self.assertRaises(ValueError):
            list(cost.slices([1]))
