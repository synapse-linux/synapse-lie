#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for the PLE read overlap and the diagnostic gate."""
import json
import unittest

from c1_ple_hint import screen
from primary_hint.overlap import bracket, overlap
from primary_hint.service import service, signature


class OwnerInterval(unittest.TestCase):
    def records(self, left, right, advised=False):
        def row(name, *values):
            return 'G01_'+name+' '+json.dumps(values)
        lines = [row('PLE', 0, 1, 32768, 5242880, 10, 55, 11, 12, left, right, 56, 57),
                 row('TICKET', 1, 2, 2, 0, 10, 51, 52, 53, 55, 56),
                 row('TICKET', 2, 1, 1, 0, 60, 75, 76, 77, 78, 79)]
        for idx in (0, 1):
            lines.append(row('BATCH', 1, idx, idx, 1, 11, 12+idx, 49, 50, 1, 320, 27, 27, 18+idx))
            if advised:
                lines.append(row('READ_SERVICE', 1, idx, signature([idx]), 0, 0, 18, 8, 0, 0, 0))
        lines.append(row('BATCH', 2, 0, 0, 1, 61, 62, 70, 71, 1, 320, 7, 7, 63))
        if advised:
            lines.append(row('READ_SERVICE', 2, 0, signature([1]), 0, 0, 62, 8, 0, 0, 0))
        return lines

    def test_overlap_is_clipped_and_parallel_reads_count_once(self):
        data = overlap(self.records(25, 56))
        self.assertEqual((data['wait_ns'], data['lower_ns'], data['upper_ns']), (31, 21, 24))
        self.assertEqual((data['tg_lifetime_ns'], data['tg_read_ns']), (18, 7))

    def test_no_wait_and_late_wait(self):
        for edge in [(0, 0), (55, 56)]:
            data = overlap(self.records(*edge))
            self.assertEqual((data['lower_ns'], data['upper_ns']), (0, 0))

    def test_setup_excluded_from_read_upper_bound(self):
        data = overlap(self.records(12, 56, True))
        self.assertEqual((data['worker_ns'], data['setup_ns'], data['upper_ns']), (37, 6, 31))

    def test_bad_union_rejected(self):
        with self.assertRaises(ValueError):
            overlap(self.records(25, 54))


class Bounds(unittest.TestCase):
    def test_bracket_uses_only_complete_samples(self):
        def row(n):
            disk = dict(read_sectors=2*n, read_ms=3*n, read_ios=n, write_ios=n, write_sectors=4*n)
            return dict(start_ns=n, end_ns=n+2, block={'nvme0n1p2': disk},
                        process=dict(read_bytes=n), io_pressure_us=dict(some=n))
        samples = [row(i) for i in [1, 6, 10, 20, 25, 30]]
        data = bracket(samples, 11, 21)
        self.assertEqual((data['lead_ns'], data['lag_ns'], data['sectors']), (5, 6, 38))
        for bad in (samples[2:], samples[:-2], samples[::-1]):
            with self.assertRaises(ValueError):
                bracket(bad, 11, 21)
        samples[-2]['process']['read_bytes'] = 1
        with self.assertRaises(ValueError):
            bracket(samples, 11, 21)

    def test_block_limit_and_timing_are_independent(self):
        def accept(n, passed):
            return screen(dict(timing_pass=passed), dict(control=[100]*4, hint=[n]*4), 2)['follow_up']
        self.assertTrue(accept(102, True))
        self.assertFalse(accept(103, True))
        self.assertFalse(accept(98, False))
        with self.assertRaises(ValueError):
            screen(dict(timing_pass=True), dict(control=[0]*4, hint=[1]*4), 2)

    def test_prompt_signature_and_no_decode_advice(self):
        batches = [[1, 1, 0, 2, 1, 2, 20, 21, 2, 640, 10, 5, 8],
                   [2, 1, 0, 1, 31, 32, 40, 41, 1, 320, 4, 4, 34]]
        charges = [[1, 0, signature([5, 9]), 1, 0, 6, 2, 3, 4, 5],
                   [2, 0, signature([7]), 0, 0, 33, 2, 3, 4, 5]]

        def parse():
            lines = ['G01_BATCH '+json.dumps(v) for v in batches]
            lines.extend('G01_READ_SERVICE '+json.dumps(v) for v in charges)
            return service(lines, [5, 9], True)
        self.assertEqual(parse()['pp']['advised'], 1)
        for i, key, wrong in [(0, 2, signature([9, 5])), (0, 4, 1), (1, 3, 1), (0, 5, 11)]:
            before = charges[i][key]
            charges[i][key] = wrong
            with self.assertRaises(ValueError):
                parse()
            charges[i][key] = before


if __name__ == '__main__':
    unittest.main()
