#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject stale functions/workgroups and counts for the private IQ2 probe."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'review', Path(__file__).with_name('review-iq2-halfwave.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class Review(unittest.TestCase):
    def fixture(self, bn):
        binding = dict(tile_rows=bn, native_symbol='_Znative_exact',
                       candidate_symbol='_Zpaired_exact')
        if bn == 64:
            counts = [[40] * 512, [[0, 1, 15, 33, 49, 57, 57][e % 7] for e in range(512)]]
        else:
            counts = [[80] * 256 + [0] * 256,
                      [65] * 64 + [97] * 64 + [113] * 41 + [475] + [0] * 342]
        rows = [dict(binding='iq2-paired-wave-graph-v1', tile_rows=bn,
                     native=binding['native_symbol'], candidate=binding['candidate_symbol'],
                     grid=[10, 3, 1], native_threads=256, candidate_threads=128)]
        rows += [dict(distribution=6 + i, tile_rows=bn, counts=c)
                 for i, c in enumerate(counts)]
        return binding, rows

    def test_exact(self):
        for bn in (64, 128):
            binding, rows = self.fixture(bn)
            result = review.paired_wave_records(rows, binding)
            self.assertEqual(result['candidate_threads'], 128)

    def test_graph_faults(self):
        for bn in (64, 128):
            binding, rows = self.fixture(bn)
            faults = [dict(native_threads=128), dict(candidate_threads=256),
                      dict(candidate_threads=64), dict(grid=[10, 4, 1]),
                      dict(native='_Zwrong'), dict(candidate='_Zwrong'),
                      dict(binding='iq2-live-epilogue-graph-v1'), dict(tile_rows=16)]
            for fault in faults:
                bad = copy.deepcopy(rows)
                bad[0].update(fault)
                with self.assertRaises(AssertionError):
                    review.paired_wave_records(bad, binding)
            for bad in [rows[1:], rows + [rows[0]]]:
                with self.assertRaises(AssertionError):
                    review.paired_wave_records(bad, binding)

    def test_count_faults(self):
        for bn in (64, 128):
            binding, rows = self.fixture(bn)
            bad = copy.deepcopy(rows)
            bad[1]['counts'][0] = 999
            with self.assertRaises(AssertionError):
                review.paired_wave_records(bad, binding)
            with self.assertRaises(AssertionError):
                review.paired_wave_records(rows[:2], binding)


if __name__ == '__main__':
    unittest.main()
