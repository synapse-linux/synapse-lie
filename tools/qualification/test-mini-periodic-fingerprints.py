# SPDX-License-Identifier: MIT
"""CPU controls distinguish identical/alternating cycles and reject private text."""
import hashlib
import json
import unittest

from mini_periodic_fingerprints import periodic_runs


def keys(values):
    return [hashlib.sha256(str(v).encode()).hexdigest()for v in values]


class Periods(unittest.TestCase):
    def test_unique_and_short_repeats_do_not_manufacture_cycles(self):
        self.assertIsNone(periodic_runs(keys(range(20)))['strongest_observed_period'])
        self.assertIsNone(periodic_runs(keys('ABABC'))['strongest_observed_period'])

    def test_identical_run_prefers_fundamental_period(self):
        row=periodic_runs(keys('A'*15))['strongest_observed_period']
        self.assertEqual((row['period_turns'],row['span_turns'],row['complete_cycles']),(1,15,15))

    def test_alternation_can_repeat_without_identical_neighbors(self):
        seq=keys('AB'*6)
        self.assertTrue(all(a!=b for a,b in zip(seq,seq[1:])))
        row=periodic_runs(seq)['strongest_observed_period']
        self.assertEqual((row['period_turns'],row['span_turns'],row['complete_cycles']),(2,12,6))

    def test_offset_and_partial_tail_have_exact_bounds(self):
        row=periodic_runs(keys(['x','y','z','x2','y2']+list('ABC'*5)+['end']))['strongest_observed_period']
        self.assertEqual((row['period_turns'],row['start_agent_index'],row['end_agent_index_exclusive']),(3,5,20))
        row=periodic_runs(keys('ABABABA'))['strongest_observed_period']
        self.assertEqual((row['complete_cycles'],row['partial_final_cycle_turns']),(3,1))

    def test_bad_inputs_and_raw_text_refuse_and_exports_remain_counts(self):
        for value in([],['PRIVATE_SENTINEL'],['a'*63],['F'*64],None):
            with self.subTest(value=value),self.assertRaises(ValueError):periodic_runs(value)
        for period,cycles in((0,3),(65,3),(True,3),(32,1),(32,False)):
            with self.subTest(period=period,cycles=cycles),self.assertRaises(ValueError):periodic_runs(keys('AB'*4),period,cycles)
        public=json.dumps(periodic_runs(keys(['PRIVATE_SENTINEL','other']*4)))
        self.assertNotIn('PRIVATE_SENTINEL',public)
        self.assertNotIn('other',public)


if __name__=='__main__':
    unittest.main(verbosity=2)
