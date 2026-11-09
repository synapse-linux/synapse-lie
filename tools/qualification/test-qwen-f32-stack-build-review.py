# SPDX-License-Identifier: MIT
"""CPU reviewer controls, not actual matched-loader build/GPU evidence."""
import copy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import qwen_f32_stack_build as builder
import qwen_f32_stack_build_review as reviewer


def fixture():
    contract = dict(expected_model_image_sha256=[f'{index:064x}' for index in range(39)],
                    expected_fixture_image_sha256=[f'{index:064x}' for index in range(6)])
    receipt = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        future_grant=False, GPU_numerical_units_recompiled=False, actual_loaded_images_verified=False,
        dynamic_runtime_closure_verified=False, numerical_or_quality_or_performance_qualified=False,
        normal_default_changed=False, exactly_one_host_archive_member_changed_per_arm=True,
        all_39_model_numerical_images_exact=True,
        arms={arm: dict(archive=dict(changed_members=['device_model.cpp.o'], other_members_exact=True),
            clients={role: dict(embedded_image_sha256=contract['expected_model_image_sha256'])
                     for role in builder.CLIENTS}) for arm in builder.ARMS},
        numerical_client=dict(private_loader_exercised=False, GPU_executed=False,
            embedded_image_sha256=contract['expected_fixture_image_sha256']))
    return receipt, contract


class ReviewMethods(unittest.TestCase):
    def test_complete_metadata_does_not_claim_numerics_or_runtime_loading(self):
        receipt, contract = fixture()
        reviewer.receipt_contract(receipt, contract)
        self.assertFalse(receipt['numerical_or_quality_or_performance_qualified'])
        self.assertFalse(receipt['actual_loaded_images_verified'])

    def test_incomplete_or_promoted_metadata_and_changed_images_are_refused(self):
        receipt, contract = fixture()
        changes = [('passed', False), ('GPU_masked', False), ('GPU_used', True),
                   ('model_inference', True), ('future_grant', True),
                   ('GPU_numerical_units_recompiled', True), ('actual_loaded_images_verified', True),
                   ('dynamic_runtime_closure_verified', True),
                   ('numerical_or_quality_or_performance_qualified', True),
                   ('normal_default_changed', True), ('exactly_one_host_archive_member_changed_per_arm', False)]
        for key, value in changes:
            bad = copy.deepcopy(receipt);bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): reviewer.receipt_contract(bad, contract)
        for defect in ('missing-arm', 'missing-client', 'unrelated-member', 'model-image', 'fixture-image', 'fixture-GPU'):
            bad = copy.deepcopy(receipt)
            if defect == 'missing-arm': bad['arms'].pop('parent')
            elif defect == 'missing-client': bad['arms']['parent']['clients'].pop('server')
            elif defect == 'unrelated-member': bad['arms']['parent']['archive']['changed_members'].append('numeric.hip.o')
            elif defect == 'model-image': bad['arms']['parent']['clients']['server']['embedded_image_sha256'][-1] = 'f' * 64
            elif defect == 'fixture-image': bad['numerical_client']['embedded_image_sha256'].pop()
            else: bad['numerical_client']['GPU_executed'] = True
            with self.subTest(defect=defect), self.assertRaises(ValueError): reviewer.receipt_contract(bad, contract)

    def test_actual_journal_requires_exact_recipe_and_real_zero_exit(self):
        expected = [dict(name='compile-loader', argv=['/usr/bin/c++', '-O2', '-std=c++20', 'CPU-fixture.cpp'], cwd='/CPU-fixture')]
        journal = [dict(**expected[0], actual_exit_code=0, timed_out=False, launch_error=None)]
        reviewer.journal_contract(journal, expected)
        for key, value in [('actual_exit_code', 1), ('actual_exit_code', False),
                           ('actual_exit_code', None), ('timed_out', True),
                           ('launch_error', 'missing compiler'), ('cwd', '/other')]:
            bad = copy.deepcopy(journal);bad[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError): reviewer.journal_contract(bad, expected)
        bad = copy.deepcopy(journal);bad[0]['argv'][1] = '-O3'
        with self.assertRaises(ValueError): reviewer.journal_contract(bad, expected)
        with self.assertRaises(ValueError): reviewer.journal_contract([], expected)
        with self.assertRaises(ValueError): reviewer.journal_contract(journal * 2, expected)

    def test_independent_real_archive_comparison_detects_unrelated_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);private = root / 'private';private.mkdir()
            for name, data in [('head.o', b'head CPU metadata'), ('device_model.cpp.o', b'original CPU loader'),
                               ('tail.o', b'tail CPU metadata')]: (root / name).write_bytes(data)
            original, changed = root / 'original.a', private / 'new.a'
            members = ['head.o', 'device_model.cpp.o', 'tail.o']
            subprocess.run(['/usr/bin/ar', 'rc', str(original), *members], cwd=root, capture_output=True, check=True)
            changed.write_bytes(original.read_bytes())
            replacement = private / 'device_model.cpp.o';replacement.write_bytes(b'new CPU loader')
            subprocess.run(['/usr/bin/ar', 'r', str(changed), str(replacement)], capture_output=True, check=True)
            call = lambda name, argv: subprocess.run(argv, capture_output=True, check=True).stdout
            result = reviewer.archive_check(original, changed, replacement, members, call)
            self.assertEqual(result['device_model.cpp.o'], builder.sha(replacement))
            self.assertEqual(result['head.o'], builder.sha(root / 'head.o'))
            (private / 'tail.o').write_bytes(b'unrelated CPU corruption')
            subprocess.run(['/usr/bin/ar', 'r', str(changed), str(private / 'tail.o')], capture_output=True, check=True)
            with self.assertRaisesRegex(ValueError, 'tail.o'):
                reviewer.archive_check(original, changed, replacement, members, call)
            with self.assertRaisesRegex(ValueError, 'order'):
                reviewer.archive_check(original, changed, replacement, list(reversed(members)), call)

    def test_review_requires_masked_live_admission_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'workspace';root.mkdir()
            with patch.dict(os.environ, {key: '' for key in builder.MASKS}), self.assertRaises(ValueError): reviewer.review(root)
            with patch.dict(os.environ, {key: '-1' for key in builder.MASKS}), self.assertRaises(FileNotFoundError): reviewer.review(root)
            self.assertFalse((root / 'review').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
