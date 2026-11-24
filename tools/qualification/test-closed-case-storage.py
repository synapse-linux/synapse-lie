#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject stale hardcoded profile names and incomplete post-release inventories."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from closed_case_storage import check_closed_case_storage


class ClosedStorage(unittest.TestCase):
    def fixture(self, root, cases):
        current = dict(passed=True, path='/original/read-only.gguf', source_bytes=123)
        plan = dict(cases=cases, case_specs=[dict(name=n) for n in cases],
                    expected_source_storage=current)
        for i, name in enumerate(cases):
            (root / f'{i}-{name}-storage.json').write_text(json.dumps(current))
        return plan, current

    def test_original_and_changed_profile_order(self):
        for cases in [['profile-private-off', 'warmup'],
                      ['profile-normal', 'profile-private-off', 'profile-private-on']]:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); plan, current = self.fixture(root, cases)
                self.assertEqual(check_closed_case_storage(root, plan, current)
                                 ['backing_inspection_cases'], len(cases))

    def test_every_case_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, current = self.fixture(root, ['profile-normal', 'profile-private-off'])
            second = root / '1-profile-private-off-storage.json'
            raw = second.read_bytes(); second.unlink()
            with self.assertRaises(ValueError):check_closed_case_storage(root, plan, current)
            # The obsolete first-profile name cannot satisfy the real index1.
            (root / '0-profile-private-off-storage.json').write_bytes(raw)
            with self.assertRaises(ValueError):check_closed_case_storage(root, plan, current)
            second.write_text(json.dumps(dict(current, source_bytes=124)))
            with self.assertRaises(ValueError):check_closed_case_storage(root, plan, current)
            second.unlink(); second.symlink_to(root / '0-profile-normal-storage.json')
            with self.assertRaises(ValueError):check_closed_case_storage(root, plan, current)

    def test_contract_faults(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan, current = self.fixture(root, ['profile-normal'])
            for bad_cases in [[], ['x', 'x'], ['../escape'], ['x/y'], [1], ['x' * 129]]:
                bad = copy.deepcopy(plan); bad['cases'] = bad_cases
                with self.assertRaises(ValueError):check_closed_case_storage(root, bad, current)
            for specs in [[], [dict(name='wrong')], ['invalid']]:
                bad = copy.deepcopy(plan); bad['case_specs'] = specs
                with self.assertRaises(ValueError):check_closed_case_storage(root, bad, current)
            for value in [dict(current, passed=False), dict(current, source_bytes=124), None]:
                with self.assertRaises(ValueError):check_closed_case_storage(root, plan, value)


if __name__ == '__main__':
    unittest.main()
