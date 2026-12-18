#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for launch conditions and sparse block observations."""
import unittest

from c1_ple_paced import equal_reads
from primary_hint.timeline import PART, align, pace


class ClockTest(unittest.TestCase):
    def setUp(self):
        def sample(t, peak):
            return dict(inflight=0, temperatures={'temp1_input': 42000, 'temp2_input': peak},
                        ns=t, cpu_mc=71000, eligible=peak<=58000)
        self.receipt = dict(samples=[sample(101, 60000), sample(1000000101, 58000),
                                     sample(2000000101, 57000)], wait_ns=2000000035)

    def verify(self):
        return pace(self.receipt, 2000000110, 2000000035)

    def test_require_two_complete_eligible_samples(self):
        self.assertEqual(self.verify()['count'], 3)
        for key, value in [('ns', 2000000100), ('ns', 2000000110),
                           ('inflight', 1), ('eligible', False), ('cpu_mc', 100001)]:
            row = self.receipt['samples'][-1]
            old = row[key]
            row[key] = value
            with self.assertRaises(ValueError):
                self.verify()
            row[key] = old

    def test_do_not_skip_a_valid_start(self):
        row = self.receipt['samples'][0]
        row['temperatures']['temp2_input'] = 56000
        row['eligible'] = True
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_interpolation_between_reads(self):
        tickets = [dict(submitted_ns=10, ready_ns=30, calls=2, longest_read_union_ns=7),
                   dict(submitted_ns=32, ready_ns=35, calls=0, longest_read_union_ns=0)]
        def batch(start, ns):
            return [2, 1, 0, 1, 10, start, start+ns, start+ns, 1, 320, ns, ns, start]
        def sample(a, b, inflight):
            return dict(start_ns=a, end_ns=b, block={PART: dict(inflight=inflight)})
        batches = [batch(12, 3), batch(21, 4)]
        samples = [sample(9, 12, 123), sample(12, 15, 0), sample(16, 20, 77),
                   sample(22, 23, 3), sample(24, 26, 42)]
        t, empty = align(tickets, batches, samples)
        self.assertEqual((t['samples'], t['inflight_max']), (2, 3))
        self.assertIsNone(empty['inflight_max'])
        self.assertEqual(align(tickets, batches, samples[:2])[0]['inflight_max'], 0)
        with self.assertRaises(ValueError):
            align(tickets, batches[1:], samples)
        with self.assertRaises(ValueError):
            align(tickets, batches, samples[::-1])

    def test_common_bytes_do_not_replace_row_identity(self):
        rows = {f'observe-{m}-{i}': dict(tg_read_signature=m, tg_read_count=2, tg_calls=4, tg_blocks=16)
                for m in ['q4-ar', 'q2-mtp'] for i in range(8)}
        self.assertEqual(len(equal_reads(rows, rows)), 2)
        for key in ('tg_read_signature', 'tg_blocks', 'tg_read_count', 'tg_calls'):
            altered = dict(rows)
            altered['observe-q2-mtp-0'] = dict(rows['observe-q2-mtp-0'], **{key: 1234})
            with self.assertRaises(ValueError):
                equal_reads(rows, altered)


if __name__ == '__main__':
    unittest.main()
