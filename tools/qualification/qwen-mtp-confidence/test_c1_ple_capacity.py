# SPDX-License-Identifier: MIT
import unittest

from c1_ple_capacity import compare, summarize


class CapacityControl(unittest.TestCase):
    def setUp(self):
        labels = ('entry', 'sequence_begin', 'sequence_end', 'issue')
        self.samples = [[i, name]+[0]*17 for i, name in enumerate(labels)]
        self.samples[1][10] = 100
        self.samples[1][11] = 60
        self.samples[1][17] = 240
        self.samples[2][4] = 2
        self.samples[2][10] = 91
        self.samples[2][11] = 64
        self.samples[2][17] = 250
        self.samples[3][4] = 3
        self.long = summarize(self.samples)
        self.short = dict(self.long, allocation_bytes=2, scans=3, missing_issue=0)

    def test_only_sequence_deltas_and_issue_missing(self):
        self.assertEqual(self.long['available_drop_kib'], 9)
        self.assertEqual(compare(self.long, self.short, 8),
                         dict(delta_bytes=8, delta_scans=1, delta_missing=3,
                              eligible=True, supports=True))

    def test_guards_apply_to_both_arms(self):
        for i, j in ((0, 4), (1, 4), (3, 14), (3, 16)):
            with self.subTest(sample=i, field=j):
                samples = [r.copy() for r in self.samples]
                samples[i][j] = 1
                changed = summarize(samples)
                self.assertFalse(compare(changed, self.short, 8)['eligible'])
                other = dict(self.short, advice=changed['advice'],
                             earlier_missing=changed['earlier_missing'])
                self.assertFalse(compare(self.long, other, 8)['eligible'])
        self.assertFalse(compare(self.long, self.short, 9)['eligible'])

    def test_both_effects_required(self):
        for field in ('scans', 'missing_issue'):
            for value in (0, 1):
                other = dict(self.short, **{field: self.long[field]+value})
                self.assertFalse(compare(self.long, other, 8)['supports'])

    def test_multiple_sessions_rejected(self):
        with self.assertRaises(ValueError):
            summarize(self.samples[1:3]+self.samples)
