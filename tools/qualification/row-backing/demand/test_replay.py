#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counter and paired decision fixtures. No inference."""
import unittest
from replay import compare, read_counts


class Demand(unittest.TestCase):
    def test_partial_reads(self):
        self.assertEqual(read_counts(['G01_DEMAND [5,2]'], [32768,0,9], True), [5,2])

    def test_invalid_marker(self):
        for markers in ([], ['[0,0]', '[0,1]'], ['[1]'], ['[1,2,3]'], ['[false,1]'],
                        ['[1,-1]'], ['[1,99]'], ['[0.0,1]']):
            with self.subTest(markers=markers), self.assertRaises(ValueError):
                read_counts(['G01_DEMAND ' + m for m in markers], [32768,0,9], True)

    def test_control_selection(self):
        with self.assertRaises(ValueError):
            read_counts(['G01_DEMAND [1,0]'], [32768,0,9], False)

    def test_split_required(self):
        with self.assertRaises(ValueError):
            read_counts(['G01_DEMAND [0,0]'], [0,0,9], False)

    @staticmethod
    def runs():
        def sample(is_new):
            return dict(storage=[32768,0,9], demand=[2,1] if is_new else [0,0],
                        host_plan='same',
                        points=[dict(pp_ns=100, tg_ns=95 if is_new else 100,
                                     outputs='s', changed=0, drafted=8, accepted=5)
                                for _ in range(4)])
        return {k:sample(k.startswith('new')) for k in ('new-a','ref-a','ref-b','new-b')}

    def test_strict_gate(self):
        self.assertTrue(compare(self.runs(), 'mtp')['trial_passed'])
        for key, value in (('pp_ns',101), ('tg_ns',103), ('changed',1),
                           ('drafted',9), ('accepted',4)):
            with self.subTest(key=key):
                rows = self.runs()
                rows['new-b']['points'][2][key] = value
                self.assertFalse(compare(rows, 'mtp')['trial_passed'])

    def test_no_demand_miss(self):
        rows = self.runs()
        rows['new-a']['demand'] = [3,0]
        self.assertFalse(compare(rows, 'mtp')['trial_passed'])

    def test_no_speedup(self):
        rows = self.runs()
        for row in rows.values():
            for point in row['points']:
                point['tg_ns'] = 100
        case = compare(rows, 'mtp')
        self.assertTrue(case['timing_screen'])
        self.assertFalse(case['trial_passed'])


if __name__ == '__main__':
    unittest.main()
