# SPDX-License-Identifier: MIT
"""Synthetic row-order and frontier checks for the SSD diagnostic."""
import json
import unittest

from q2_ssd_rows import witness
from q2_ssd_row_report import compare


def capture():
    rows, jobs = [], []
    for i in range(8):
        token = 50+i
        rows.append([1, i, 8, 7-i, 2048, 2, 2, 1, 0, 0, 1, token, 1, 0, 2049, [token]])
        jobs.append(dict(user=i, output_ids=[token, token+5], decode_calls=2,
                         mtp_accepted_tokens=0, mtp_drafted_tokens=1))
    for i in reversed(range(8)):
        rows.append([9-i, 0, 1, 7-i, 2049, 1, 0, 0, 0, 0, 0, 55+i, 0, 0, 2050, [55+i]])
    sample = dict(decode_batches=1, decode_batch_rows=8, decode_single_calls=8)
    return rows, jobs, sample


def lines(rows):
    return ['G01_SSD_ROW '+json.dumps(row) for row in rows] + ['G01_SSD_END [9,16,8]']


class RowTest(unittest.TestCase):
    def test_compare_matches_token_frontiers_after_a_skipped_anchor(self):
        rows, _, _ = capture()
        start, following = rows[0], rows[-1]
        accepted = list(start)
        accepted[13:] = [1, 2050, [50, 55]]
        result = compare([start, following], [accepted])
        self.assertEqual((result['shared'], result['left_only'], result['right_only']), (1, 1, 0))
        self.assertEqual([r['offset'] for r in result['first']], [0, 0])
        self.assertEqual([r['accepted'] for r in result['first']], [0, 1])

    def test_only_different_group_size_keeps_proposal_parity(self):
        rows, _, _ = capture()
        small = list(rows[0])
        small[2] = 2
        self.assertIsNone(compare([rows[0]], [small])['first'])

    def test_differing_draft_counts_can_keep_the_same_anchor(self):
        rows, _, _ = capture()
        serial = list(rows[0])
        serial[2], serial[6:11], serial[12] = 1, [1, 0, 0, 1, 0], 0
        first = compare([serial], [rows[0]])['first']
        self.assertEqual([r['mode'] for r in first], ['cycle', 'batch'])
        self.assertEqual([r['drafted'] for r in first], [0, 1])
        self.assertEqual([r['accepted'] for r in first], [0, 0])

    def test_match_by_output_not_admission_or_group_order(self):
        rows, jobs, sample = capture()
        streams = witness(lines(rows), jobs, sample)
        for i, stream in enumerate(streams):
            self.assertEqual(stream, [rows[i], rows[15-i]])

    def test_reject_dropped_duplicate_or_changed_records(self):
        rows, jobs, sample = capture()
        good = lines(rows)
        for bad in (good[1:], good[:-1], good+[good[-1]], ['G01_SSD_INVALID']+good):
            with self.assertRaises(ValueError):
                witness(bad, jobs, sample)
        for col in (0, 1, 2, 3, 4, 6, 7, 9, 11, 12, 13, 14):
            rows, jobs, sample = capture()
            rows[1][col] += 1
            with self.subTest(col=col), self.assertRaises(ValueError):
                witness(lines(rows), jobs, sample)

    def test_ambiguity_and_bad_totals(self):
        rows, jobs, sample = capture()
        jobs[0]['output_ids'] = jobs[1]['output_ids']
        with self.assertRaises(ValueError):
            witness(lines(rows), jobs, sample)
        rows, jobs, sample = capture()
        jobs[0]['mtp_drafted_tokens'] = 0
        with self.assertRaisesRegex(ValueError, 'per-user totals'):
            witness(lines(rows), jobs, sample)
        rows, jobs, sample = capture()
        sample['decode_single_calls'] = 7
        with self.assertRaisesRegex(ValueError, 'call counts'):
            witness(lines(rows), jobs, sample)
