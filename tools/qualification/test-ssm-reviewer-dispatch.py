#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check schema dispatch before the large archived-array phase of review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'ssm_review', Path(__file__).with_name('review-ssm-wave16.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class ReachedArrayPhase(Exception):
    pass


class SchemaDispatch(unittest.TestCase):
    def test_review_entry_preserves_legacy_and_new_modes(self):
        modes = [
            ('wave16', (False, False, False, False)),
            ('group4', (True, False, False, False)),
            ('input-late', (False, True, False, False)),
            ('feature-reuse', (False, False, True, False)),
            ('stages', (False, False, False, True)),
            ('stages.v2', (False, False, False, True)),
        ]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'fixture.jsonl').write_text('{"entry_probe":true}\n')
            for schema, flags in modes:
                with self.subTest(schema=schema):
                    variant,_,version=schema.partition('.')
                    raw = json.dumps({
                        'schema': f'synapse-lie.ssm-{variant}-component.{version or "v1"}',
                        'cases': ['fixture'], 'performance_assessed': variant!='stages',
                        'array_encoding': 'interleaved-16k-v1',
                    }).encode()
                    (root / 'plan.json').write_bytes(raw)

                    def inspect(logs, group4, input_late, feature_reuse, stage):
                        self.assertEqual(logs, [{'entry_probe': True}])
                        actual = (group4, input_late, feature_reuse, stage)
                        self.assertTrue(all(type(x) is bool for x in actual))
                        self.assertEqual(actual, flags)
                        raise ReachedArrayPhase

                    with patch.object(review, 'log_check', side_effect=inspect):
                        with self.assertRaises(ReachedArrayPhase):
                            review.check(root, hashlib.sha256(raw).hexdigest())
                        with self.assertRaises(AssertionError):
                            review.check(root, '0' * 64)


if __name__ == '__main__':
    unittest.main()
