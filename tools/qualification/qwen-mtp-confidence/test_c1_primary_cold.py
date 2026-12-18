#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for the initial page state and cold comparison."""
import json
import unittest

from c1_primary_cold import LENGTH, ORIGINS, attribution, cold_record
from c1_attention import matched


class Primary(unittest.TestCase):
    def setUp(self):
        self.row = [7, 42, 43, ORIGINS['q4'], LENGTH, LENGTH//4096, 0]
        self.asset = dict(stat=dict(device=7, inode=42, bytes=ORIGINS['q4']+LENGTH))

    def observe(self, *rows):
        lines = ['G01_COLD_PRIMARY '+json.dumps(row) for row in rows]
        return cold_record(lines, 'q4', self.asset)

    def test_require_one_full_view(self):
        self.assertEqual(self.observe(self.row), self.row)
        for args in [(), (self.row, self.row), (self.row[:-1],), (None,)]:
            with self.assertRaises(ValueError):
                self.observe(*args)

    def test_reject_wrong_file_offset_extent_or_residency(self):
        for slot, value in [(0, 6), (1, 41), (2, 42), (2, 0), (3, ORIGINS['q2']),
                            (4, LENGTH-4096), (5, LENGTH//4096-1), (6, 2), (6, True)]:
            row = self.row.copy()
            row[slot] = value
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                self.observe(row)
        self.asset['stat']['bytes'] -= 1
        with self.assertRaises(ValueError):
            self.observe(self.row)

    def test_one_slow_decode_blocks_a_positive_median(self):
        ids = list(range(128))
        a = dict(output_ids=ids, mtp_drafted_tokens=0, mtp_accepted_tokens=0, decode_calls=128,
                 checkpoint_prefill_ns=1000, checkpoint_decode_ns=1000)
        b = dict(a, checkpoint_prefill_ns=900, checkpoint_decode_ns=990)
        gate = dict(improving_pairs=3, median_pp_gain_pct=0.1, max_tg_loss_pct=2)
        results = matched([a]*4, [dict(b, checkpoint_decode_ns=1030), b, b, b], ids, gate, 'ar')
        self.assertGreater(results['tg']['median_pct'], 0)
        self.assertFalse(results['timing_pass'])

    def test_select_worst_rate_even_if_another_pair_loses_more_time(self):
        def pair(base, extra, wait):
            return dict(control_ns=dict(tg=base), quad_ns=dict(tg=base+extra),
                        change_ns=dict(pp_remaining=-1, tg=extra, tg_wait=wait,
                                       tg_remaining=extra-wait, stream=1))
        pairs = dict(a=pair(200, 8, 4), b=pair(100, 6, 3))
        result = attribution(pairs)
        self.assertEqual(result['worst_pair'], 'b')
        self.assertEqual(result['remaining_change_ns'], 3)
        pairs['b']['change_ns']['tg_wait'] = 4
        with self.assertRaises(ValueError):
            attribution(pairs)


if __name__ == '__main__':
    unittest.main()
