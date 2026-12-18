# SPDX-License-Identifier: MIT
import unittest

from c1_ple_ordinary import attribution, classify, required, signature


class OrdinaryFile(unittest.TestCase):
    def setUp(self):
        self.pages = required(list(range(32055)))
        self.record = [1, 2, 2505, signature(self.pages), 1, 2, 3, 4, 8, 9,
                       1, 2, 3, 4, 5, 6, 7, 2477]

    def test_partial_last_page_and_spanning_rows(self):
        self.assertEqual(self.pages, list(range(2505)))
        rows = [12 + i*64 for i in range(32055)]
        self.assertEqual(required(rows), [j*5+p for j in range(len(rows)) for p in (0, 1)])

    def test_transitions(self):
        row = classify(self.record, self.pages, 5, 7)
        self.assertEqual([row[k] for k in ('missing_initial', 'still_missing', 'lost',
                                           'gained', 'missing_at_issue', 'missing_exit')],
                         [10, 3, 11, 7, 14, 16])

    def test_reject_ambiguous_evidence(self):
        for i, change in [(2, 1), (3, -1), (7, 2), (8, -2), (10, -2), (17, -1)]:
            bad = self.record.copy()
            bad[i] += change
            with self.subTest(field=i), self.assertRaises(ValueError):
                classify(bad, self.pages, 5, 7)
        with self.assertRaises(ValueError):
            required([1] * 32055)

    def test_long_wait_does_not_imply_a_miss(self):
        rules = dict(long_wait_ns=50, dominant_fraction=0.5,
                     preexisting_bins=[0, 1], loss_bins=[4, 5])
        for absent, lost, label in [(0, 0, 'unexplained'), (1, 1, 'mixed'),
                                    (2, 1, 'preexisting'), (1, 2, 'load interval')]:
            row = dict(missing_at_issue=absent+lost, transitions=[0, absent, 0, 0, 0, lost, 0, 0])
            self.assertEqual(attribution(row, 50, rules), label)
            self.assertEqual(attribution(row, 49, rules), 'short')
