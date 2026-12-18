#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for the cold-pair diagnostic, without GPU work."""
import json
import unittest
from replay import ar_budget, check_blocked_times, check_repeat, deltas, partitions


class ParentSamples(unittest.TestCase):
    def setUp(self):
        def sample(t, io):
            return dict(plan='p', receipt='r', pages=2, stable_file_identities=True,
                        read_bytes_delta=io,
                        samples=[dict(which=k, bits='10', wall_start_ns=t+i, elapsed_ns=1)
                                 for i, k in enumerate(('original', 'plain', 'plain', 'original'))])
        self.first, self.second = sample(10, 36864), sample(20, 0)
        check_repeat(self.first, self.second)

    def test_equal_counts_can_hide_changed_locations(self):
        self.second['samples'][2]['bits'] = '01'
        with self.assertRaisesRegex(ValueError, 'sample masks'):
            check_repeat(self.first, self.second)

    def test_repeat_must_be_clean_and_independent(self):
        for field, value in (('read_bytes_delta', 4096), ('receipt', 'other'),
                             ('samples', self.first['samples'])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_repeat(self.first, {**self.second, field: value})


class Tickets(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.empty = [42, 43, 25000120]
        for j in range(4):
            t = (j+1)*100
            self.rows.extend([
                [2*j+1, 32768, 1, 0, 32000, 32000, t, t+60, t+50, t+63],
                [2*j+2, 16, 0, 0, 12, 12, t+70, t+72, 0, t+77]
            ])

    def parse(self, trial=True):
        lines = ['G01_EMPTY ' + json.dumps(self.empty)]
        lines.extend('G01_COLD ' + json.dumps(row) for row in self.rows)
        return partitions(lines, trial, [0,128000,48], [0,48] if trial else [0,0])

    def test_wait_excludes_overlapped_time_and_collection(self):
        for part in self.parse():
            self.assertEqual(part['pp_ready_ns'], 60)
            self.assertEqual(part['pp_wait_ns'], 10)
            self.assertEqual(part['demand_wait_ns'], 0)

    def test_budget_subtracts_only_prompt_wait(self):
        point = dict(pp_ns=1_600_000_000, reader=dict(pp_wait_ns=300_000_000,
                                                       demand_wait_ns=50_000_000))
        wall, wait, rest, over = ar_budget(point)
        self.assertEqual((wall, wait, rest), (1600, 300, 1300))
        self.assertAlmostEqual(over, 162.22222222)

    def test_wrong_geometry_or_alias(self):
        for bad in ([42,43,25000119], [42,42,25000120]):
            self.empty = bad
            with self.assertRaises(ValueError):
                self.parse()

    def test_reject_control_switch(self):
        with self.assertRaisesRegex(ValueError, 'demand routing'):
            self.parse(False)

    def test_missing_event(self):
        del self.rows[1]
        with self.assertRaisesRegex(ValueError, 'ticket order'):
            self.parse()

    def test_missing_demand_at_end(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'frontiers'):
            self.parse()

    def test_bad_wait(self):
        self.rows[0][8] = 161
        with self.assertRaisesRegex(ValueError, 'ticket order'):
            self.parse()

    def test_wait_overlap(self):
        self.rows[1][6:9] = [130, 170, 140]
        with self.assertRaisesRegex(ValueError, 'overlapping waits'):
            check_blocked_times(['G01_COLD ' + json.dumps(r) for r in self.rows])

    def test_changed_counts(self):
        self.rows[3][4] -= 1
        with self.assertRaisesRegex(ValueError, 'demand counter'):
            self.parse()

    def test_first_prompt_must_be_cold(self):
        self.rows[0][3:5] = [1,31999]
        with self.assertRaisesRegex(ValueError, 'unexpected first primary'):
            self.parse()

    def test_opposite_directions_and_phase_separation(self):
        def run(base, wait):
            return dict(points=[dict(tg_ns=base, pp_ns=100,
                                     reader=dict(pp_wait_ns=0, demand_wait_ns=wait))])
        runs = {'ref-a':run(60,40), 'new-a':run(45,28),
                'ref-b':run(50,27), 'new-b':run(54,36)}
        self.assertEqual(deltas(runs, 0, 'tg'), [
            dict(elapsed_ns=-15, blocked_ns=-12, remainder_ns=-3),
            dict(elapsed_ns=4, blocked_ns=9, remainder_ns=-5)])
        self.assertEqual([x['blocked_ns'] for x in deltas(runs, 0, 'pp')], [0,0])


if __name__ == '__main__':
    unittest.main()
