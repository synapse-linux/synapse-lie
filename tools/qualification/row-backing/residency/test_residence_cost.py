# SPDX-License-Identifier: MIT
"""Counterexamples for the offline Q4 page and I/O ledger."""
import unittest

import geometry
from residence_cost import interval, match


def poll(start, stop, value):
    return [0, 0, value, 0, 0, 0, start, stop]


class PageWindow(unittest.TestCase):
    def test_straddling_row_and_sorted_digest(self):
        self.assertEqual(geometry.pages([12]), {0, 1})
        self.assertEqual(geometry.pages([63, 64]), {4, 5})
        self.assertEqual(geometry.digest([3, 5]), geometry.digest([5, 3]))

    def test_history_crosses_boundary_and_eos_resets_it(self):
        vec = geometry.vectors()
        block = [0]*geometry.CHUNK
        fresh = next(geometry.windows(block, vec))
        for last in (42, 248044):
            prior = block[:-1] + [last]
            _, carried = geometry.windows(prior + block, vec)
            self.assertEqual(carried == fresh, last == 248044)
        for invalid in ([], [1], [True]*geometry.CHUNK, [-1]*geometry.CHUNK, [248320]*geometry.CHUNK):
            with self.assertRaises(ValueError):
                list(geometry.windows(invalid, vec))

    def test_read_brackets_exclude_straddling_polls(self):
        rows = [poll(2, 4, 10), poll(5, 7, 18), poll(8, 9, 20),
                poll(10, 11, 24), poll(12, 14, 30), poll(15, 16, 40)]
        self.assertEqual(interval(rows, 6, 13), [4, 30])
        self.assertEqual(interval(rows, 7, 8), [0, 2])
        for bad in (rows[1:], rows[:-1], list(reversed(rows)), rows + [poll(18, 19, 38)]):
            with self.assertRaises(ValueError):
                interval(bad, 6, 13)

    def test_prior_targets_bound_new_misses(self):
        point = dict(depth=2048, missing=67, wait=12, survey=3, pp=100, blocks=8, tg=40, tg_wait=10)
        ticket = dict(g=7, jobs=90, reads=83, exposed=12, submit=10, ready=32, start=20)
        layout = dict(jobs=90, pages=100, signature=70, depth=2048)
        survey = [7, 11, 14, 100, 67, 70, 8, 3]
        row = match(point, ticket, layout, survey, 50)
        self.assertEqual((row["new_missing_min"], row["new_missing_max"]), (17, 50))
        self.assertEqual((row["pp_other_ns"], row["tg_other_ns"], row["worker_bytes"]), (85, 30, 4096))
        for i in range(7):
            altered = survey.copy()
            altered[i] += 1
            with self.assertRaises(ValueError):
                match(point, ticket, layout, altered, 50)
        for delta in (dict(pp=14), dict(tg=9), dict(depth=0)):
            with self.assertRaises(ValueError):
                match({**point, **delta}, ticket, layout, survey, 50)
