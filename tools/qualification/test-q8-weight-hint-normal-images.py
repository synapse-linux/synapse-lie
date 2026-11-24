# SPDX-License-Identifier: MIT
"""CPU method fixtures, never a new normal artifact or GPU-load certificate."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('normal_Q8_image_custody', Q / 'q8-weight-hint-normal-images.py')
subject = importlib.util.module_from_spec(spec);spec.loader.exec_module(subject)


def code(tag):
    return b'\x7fELF' + tag.encode().ljust(64, b' ')


def capture(directory, expected, mtp):
    directory.mkdir()
    rows = []
    for role, source in [('parent', 'native'), ('candidate', 'native' if mtp else 'hint')]:
        raw = expected[source]
        (directory / ('expected-' + role + '.hsaco')).write_bytes(raw)
        (directory / ('loaded-' + role + '-storage.hsaco')).write_bytes(raw)
        rows.append(dict(name=role, expected_prefix_bytes=len(raw), loaded_storage_bytes=len(raw)))
    record = dict(passed=True, memory_objects_observed=39, targets=rows)
    (directory / 'loaded-codeobjects.json').write_text(json.dumps(record))
    return record


def fixture(root):
    expected = {'native': code('CPU native fixture'), 'hint': code('CPU hint fixture')}
    images = []
    for index, raw in enumerate([*expected.values(), *[code('CPU other image ' + str(i)) for i in range(37)]]):
        path = root / ('image-' + str(index));path.write_bytes(raw);images.append(path)
    native = subject.digest(expected['native']);hint = subject.digest(expected['hint'])
    body = b'CPU function-extent fixture; not machine code'
    contract = dict(original38_image_sha256=[native, *[subject.digest(p.read_bytes())for p in images[2:]]],
        hint_symbol='_ZCPUOnlyQualifiedFunction', qualified_hint_function_sha256=subject.digest(body),
        qualified_hint_function_bytes=1032)
    binary = root / 'client';binary.write_bytes(code('CPU executable fixture; not linked'))
    binary_sha = subject.digest(binary.read_bytes())
    receipt = dict(passed=True, actual_CTests=38, numerical_HIP_units_compiled=1,
        all38_original_images_exact=True, qualified_hint_function_and_metadata_exact=True,
        qualified_hint_descriptor_exact_except_validated_entry=True,
        compiled_C17_capability_from_actual_public_provider=True, shared_bench_server_captured_provider=True,
        three_MTP_views_preserved=True, GPU_used=False, model_inference=False,
        actual_normal_model_GPU_test=False, new_normal_PP_TG=False,
        normal_artifact_promoted=False, future_grant=False,
        binaries={key:dict(sha256=binary_sha, bytes=binary.stat().st_size)for key in ('bench','server','captured')},
        normal_hint_image_sha256=hint, qualified_hint_function_sha256=subject.digest(body))
    contract_path, receipt_path = root / 'contract.json', root / 'receipt.json'
    contract_path.write_text(json.dumps(contract));receipt_path.write_text(json.dumps(receipt))
    captures = root / 'captures';capture(captures, expected, False)
    pins = dict(binary_sha256=binary_sha, contract_sha256=subject.digest(contract_path.read_bytes()),
        receipt_sha256=subject.digest(receipt_path.read_bytes()), native_image_sha256=native, mtp=False)
    return dict(expected=expected, images=images, body=body, contract=contract, receipt=receipt,
        binary=binary, contract_path=contract_path, receipt_path=receipt_path, captures=captures, pins=pins)


def checked(data, output, **changes):
    pins = dict(data['pins'], **changes)
    # Override selected identities only inside this synthetic CPU fixture.
    # No original build or runtime evidence is supplied by this test.
    with patch.object(subject, 'NATIVE_FALLBACK_IMAGE', data['pins']['native_image_sha256']), \
         patch.object(subject, 'HINT_SYMBOL', data['contract']['hint_symbol']), \
         patch.object(subject, 'HINT_FUNCTION', subject.digest(data['body'])), \
         patch.object(subject, 'extract_codeobjects', return_value=data['images']), \
         patch.object(subject, 'function_extent', return_value=(0, 1032, data['body'])):
        return subject.check(data['binary'], data['contract_path'], data['receipt_path'], data['captures'], output, **pins)


class Custody(unittest.TestCase):
    def test_AR_and_native_only_capture_roles_do_not_claim_launches(self):
        expected = {'native': code('native'), 'hint': code('hint')}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for mtp in (False, True):
                directory = root / str(mtp);capture(directory, expected, mtp)
                result = subject.loaded_images(directory, expected, mtp=mtp)
                self.assertEqual(result['distinct_bound_images'], 1 if mtp else 2)
                self.assertIs(result['hint_loaded_required'], not mtp)
                self.assertFalse(result['GPU_launch_verified'])
                self.assertFalse(result['capture_origin_verified_by_this_reader'])

    def test_capture_requires_full_bytes_extents_types_and_unique_roles(self):
        expected = {'native': code('native'), 'hint': code('hint')}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for defect in ('passed', 'boolean_count', 'zero_count', 'role', 'duplicate', 'missing',
                           'boolean_extent', 'padding', 'wrong_declared', 'wrong_storage'):
                directory = root / defect;record = capture(directory, expected, False)
                if defect == 'passed': record['passed'] = False
                elif defect == 'boolean_count': record['memory_objects_observed'] = True
                elif defect == 'zero_count': record['memory_objects_observed'] = 0
                elif defect == 'role': record['targets'][0]['name'] = 'other'
                elif defect == 'duplicate': record['targets'][1] = record['targets'][0]
                elif defect == 'missing': record['targets'].pop()
                elif defect == 'boolean_extent': record['targets'][0]['loaded_storage_bytes'] = True
                elif defect == 'padding':
                    (directory / 'loaded-parent-storage.hsaco').write_bytes(expected['native'] + b'\0')
                    record['targets'][0]['loaded_storage_bytes'] += 1
                elif defect == 'wrong_declared': (directory / 'expected-parent.hsaco').write_bytes(expected['hint'])
                else: (directory / 'loaded-parent-storage.hsaco').write_bytes(expected['hint'])
                (directory / 'loaded-codeobjects.json').write_text(json.dumps(record))
                with self.subTest(defect=defect), self.assertRaises(ValueError):
                    subject.loaded_images(directory, expected, mtp=False)

    def test_complete_synthetic_artifact_requires_all39_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);data = fixture(root)
            proof = checked(data, root / 'good')
            self.assertTrue(proof['normal_artifact_bytes_bound'])
            self.assertEqual(proof['complete_embedded_images'], 39)
            for key in ('GPU_launch_verified', 'normal_artifact_promoted', 'actual_process_origin_checked_by_this_reader',
                        'original_build_retirement_checked_by_this_reader', 'hint_dispatch_exclusion_checked'):
                self.assertIs(proof[key], False)
            original = data['images'][:]
            for name, images in [('missing', original[:-1]), ('duplicate', original[:-1] + original[:1])]:
                data['images'] = images
                with self.subTest(name=name), self.assertRaises(ValueError): checked(data, root / name)

    def test_wrong_selected_function_or_image_is_not_hidden_by_true_build_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);data = fixture(root)
            native = data['pins']['native_image_sha256']
            for name, edit in [('bad_function', 'qualified_hint_function_sha256'), ('bad_symbol', 'hint_symbol')]:
                changed = copy.deepcopy(data['contract']);changed[edit] = 'wrong'
                data['contract_path'].write_text(json.dumps(changed))
                new_pin = subject.digest(data['contract_path'].read_bytes())
                with self.subTest(name=name), self.assertRaises(ValueError):
                    checked(data, root / name, contract_sha256=new_pin)
            data['contract_path'].write_text(json.dumps(data['contract']))
            with self.assertRaises(ValueError): checked(data, root / 'wrong_native', native_image_sha256='0' * 64)
            self.assertEqual(data['pins']['native_image_sha256'], native)

    def test_typed_build_receipt_keeps_static_and_runtime_claims_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);data = fixture(root)
            defects = [('actual_CTests', True), ('actual_CTests', 37), ('numerical_HIP_units_compiled', True),
                ('GPU_used', True), ('model_inference', True), ('actual_normal_model_GPU_test', True),
                ('new_normal_PP_TG', True), ('normal_artifact_promoted', True), ('future_grant', True),
                ('all38_original_images_exact', False), ('three_MTP_views_preserved', False),
                ('compiled_C17_capability_from_actual_public_provider', False)]
            for index, (key, value) in enumerate(defects):
                changed = copy.deepcopy(data['receipt']);changed[key] = value
                data['receipt_path'].write_text(json.dumps(changed))
                new_pin = subject.digest(data['receipt_path'].read_bytes())
                with self.subTest(key=key), self.assertRaises(ValueError):
                    checked(data, root / ('wrong-' + str(index)), receipt_sha256=new_pin)

    def test_frozen_file_digests_cannot_be_substituted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);data = fixture(root)
            for name in ('binary_sha256', 'contract_sha256', 'receipt_sha256'):
                with self.subTest(name=name), self.assertRaises(ValueError): checked(data, root / name, **{name:'0' * 64})

    def test_model_payload_and_nonboolean_regime_refuse_before_heavy_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);data = fixture(root)
            data['binary'].write_bytes(b'GGUF deliberately not an executable')
            with patch.object(subject, 'digest') as digest, self.assertRaises(ValueError):
                subject.check(data['binary'], data['contract_path'], data['receipt_path'], data['captures'],
                              root / 'unused', **data['pins'])
            digest.assert_not_called()
            with patch.object(subject, 'bounded') as read, self.assertRaises(ValueError):
                subject.check('/unused', '/unused', '/unused', '/unused', '/unused',
                    binary_sha256='0'*64, contract_sha256='0'*64, receipt_sha256='0'*64,
                    native_image_sha256='0'*64, mtp=1)
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
