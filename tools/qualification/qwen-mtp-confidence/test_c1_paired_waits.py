#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for grouped wall-clock and paired wait reconciliation."""
import unittest

from c1_grouped import snapshots
from c1_paired_waits import compare, partition


def sample(start):
    return dict(start_ns=start, elapsed_ns=2, read_bytes_delta=0,
                masks=dict(prompt='1'+'0'*511, decode='1'*1024))


def arm(wait, stream, reserved=1):
    job = dict(checkpoint_prefill_ns=150, checkpoint_decode_ns=120, decode_ns=115)
    stage = dict(wait_ns=wait, service_ns=145)
    calls = [dict(position=2048, emitted=1, reserved=reserved,
                  service_ns=115, stream_ns=stream, reader_ns=wait)]
    return partition(job, stage, calls), calls


class Paired(unittest.TestCase):
    def setUp(self):
        self.items = [dict(q2=sample(5), q4=sample(10)), dict(q2=sample(25), q4=sample(30))]

    def test_equal_counts_different_pages(self):
        self.items[1]['q2']['masks']['prompt'] = '01'+'0'*510
        row, stop = snapshots(self.items, 0)
        self.assertEqual(row['resident'][0], row['resident'][1])
        self.assertEqual(row['transitions']['q2']['prompt'], dict(gained=1, lost=1))
        self.assertEqual(stop, 32)

    def test_sample_across_commands(self):
        with self.assertRaisesRegex(ValueError, 'sample order'):
            snapshots(self.items, 6)

    def test_partial_or_wrong_bitmap(self):
        for bits in ('', '1'*513, 'x'*512):
            self.items[1]['q4']['masks']['prompt'] = bits
            with self.subTest(bits=len(bits)), self.assertRaisesRegex(ValueError, 'sample geometry'):
                snapshots(self.items, 0)

    def test_missing_peer(self):
        del self.items[1]['q2']
        with self.assertRaisesRegex(ValueError, 'mapping pair'):
            snapshots(self.items, 0)

    def test_io_counter_is_preserved(self):
        self.items[0]['q4']['read_bytes_delta'] = 4096
        row, _ = snapshots(self.items, 0)
        self.assertEqual(row['sample_read_bytes'], [[0, 4096], [0, 0]])

    def test_wait_and_stream_are_disjoint(self):
        with self.assertRaisesRegex(ValueError, 'nested interval'):
            arm(70, 46)

    def test_keep_mismatched_reservation_in_totals(self):
        row = compare(arm(70, 30), arm(10, 85, 2))
        self.assertEqual(row['different_reservations'], [[2048, 1, 2]])
        self.assertEqual(row['change_ns']['tg'], 0)
        self.assertEqual(row['change_ns']['tg_remaining'], 60)
        self.assertEqual(row['change_ns']['stream'], 55)
        self.assertEqual(row['change_ns']['other_executor'], 5)

    def test_changed_trajectory(self):
        a, b = arm(2, 60), arm(3, 60)
        b[1][0]['emitted'] = 2
        with self.assertRaisesRegex(ValueError, 'token transition'):
            compare(a, b)


if __name__ == '__main__':
    unittest.main()
