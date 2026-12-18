#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterexamples for launch-order attribution and unmatched initial states."""
import unittest
from c1_inverse import contrasts


def panel(order, a, b):
    rates = dict(control=[a]*4, candidate=[b]*4, paired_pct=[100*(b/a-1)]*4)
    return dict(order=order, pp=rates, tg=rates)


def samples():
    return {tag: {name: dict(model_equal=True, both_equal=True)
                  for name in ('original','inverse','rank'+str(2*i+1),'rank'+str(2*i+2))}
            for i,tag in enumerate('abcd')}


class Inverse(unittest.TestCase):
    def setUp(self):
        self.a = panel('BAABABBA', 80, 90)
        self.b = panel('ABBABAAB', 100, 120)
        self.m = samples()

    def test_compare_different_arms_at_equal_rank(self):
        rows = contrasts('q4-ar', self.a, self.b, self.m)['same_rank']
        self.assertEqual(len(rows), 8)
        for row, arm in zip(rows.values(), self.a['order'], strict=True):
            self.assertEqual(row['control_in'], 'original' if arm == 'A' else 'inverse')
            self.assertAlmostEqual(row['pp_pct'], 50 if arm == 'A' else -10)

    def test_empty_matched_stratum_never_drops_unmatched_ledger(self):
        for tag in self.m.values():
            for record in tag.values():
                record['both_equal'] = False
        self.m['a']['inverse']['model_equal'] = False
        result = contrasts('q4-ar', self.a, self.b, self.m)
        stats = result['within_summary']
        self.assertEqual(stats['all']['pairs'], 8)
        self.assertEqual(stats['model_equal']['pairs'], 7)
        self.assertEqual(stats['both_equal'], {'pairs': 0})
        self.assertEqual(result['same_rank_summary']['model_equal']['pairs'], 8)

    def test_mislabeled_model(self):
        with self.assertRaisesRegex(ValueError, 'order'):
            contrasts('q2-mtp', self.a, self.b, self.m)


if __name__ == '__main__':
    unittest.main()
