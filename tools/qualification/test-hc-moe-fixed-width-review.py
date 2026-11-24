# SPDX-License-Identifier: MIT
"""Reject stale identities and missing observations before using saved timings."""
import copy
import importlib.util
import unittest
from pathlib import Path


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


review = load('fixed_width_review', 'review-hc-moe-fixed-width.py')
legacy = load('legacy_fixture', 'test-hc-moe-register-even-review.py')


def records():
    rows = legacy.records()
    for r in rows:
        if 'timing_round' in r:
            r['fixed_width'] = r.pop('register_even')
        if 'invalid_bindings_refused' in r:
            r['invalid_bindings_refused'] = 34
    return rows


class Review(unittest.TestCase):
    def test_same_numeric_and_timing_contract(self):
        self.assertEqual(review.protocol(records()), review.base.protocol(legacy.records()))
        rows = records()
        next(r for r in rows if r.get('timing_round') == 4 and r['fixed_width'])['milliseconds'] = 20.0
        _, result = review.protocol(rows)
        self.assertEqual(result['samples_ms']['candidate'][2], 10.0)
        self.assertEqual(result['discarded_samples'], 0)

    def test_reject_legacy_or_ambiguous_identity(self):
        with self.assertRaises(AssertionError):
            review.protocol(legacy.records())
        for changed in [None, 0, 1, 'true']:
            rows = records()
            next(r for r in rows if 'timing_round' in r)['fixed_width'] = changed
            with self.assertRaises(AssertionError):
                review.protocol(rows)
        rows = records()
        next(r for r in rows if 'timing_round' in r)['register_even'] = False
        with self.assertRaises(AssertionError):
            review.protocol(rows)
        for refused in [0, 26, 33, 35]:
            rows = records()
            next(r for r in rows if 'invalid_bindings_refused' in r)['invalid_bindings_refused'] = refused
            with self.assertRaises(AssertionError):
                review.protocol(rows)

    def test_reject_each_missing_observation(self):
        original = records()
        for i in range(len(original)):
            rows = copy.deepcopy(original)
            rows.pop(i)
            with self.subTest(index=i), self.assertRaises((AssertionError, IndexError)):
                review.protocol(rows)


if __name__ == '__main__':
    unittest.main()
