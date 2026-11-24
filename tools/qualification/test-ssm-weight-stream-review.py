# SPDX-License-Identifier: MIT
"""CPU method controls only: synthetic records never qualify a HIP build."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('independent_ssm_review', Q / 'ssm-weight-stream-review.py')
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)


def records():
    journal = [dict(name=n, argv=['CPU-fixture-not-a-compiler', n],
                    actual_exit_code=0, timed_out=False) for n in reviewer.JOURNAL]
    receipt = dict(reviewer.COUNTS, journal=journal)
    receipt.update({name: True for name in reviewer.TRUE_FLAGS})
    receipt.update({name: False for name in reviewer.FALSE_FLAGS})
    case = dict(actual_exit_code=0, timed_out=False, GPU_masked=True,
                model_inference=False, future_grant=False)
    return receipt, case, journal


def route_fixture(root):
    out, q = root / 'build', root / 'tools/qualification'
    private, client = out / 'private', out / 'client'
    options = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3']
    args = [
        ['/usr/bin/cmake', '-S', str(q / 'ssm_weight_stream_build'), '-B', str(private), *options],
        ['/usr/bin/cmake', '--build', str(private), '--parallel', '2'],
        ['/usr/bin/ctest', '--test-dir', str(private), '--output-on-failure', '--output-junit', str(out / 'private-tests.xml')],
        ['/usr/bin/python3', '-B', str(q / 'test-ssm-reviewer-dispatch.py')],
        ['/usr/bin/python3', '-B', str(q / 'ssm-weight-stream-audit.py'),
         '--native-object', str(root / 'inputs/native.o'), '--sentinel-object', str(out / 'sentinel.o'),
         '--candidate-object', str(out / 'candidate.o'), '--contract', str(root / 'input-contract.json'),
         '--output', str(out / 'numerical-images')],
        ['/usr/bin/cmake', '-S', str(q / 'ssm_weight_stream_component'), '-B', str(client), *options],
        ['/usr/bin/cmake', '--build', str(client), '--parallel', '2']]
    return [dict(name=n, argv=a, actual_exit_code=0, timed_out=False) for n, a in zip(reviewer.JOURNAL, args)]


def link_fixture(root):
    out = root / 'build'
    contract = {'native_archive_sha256': 'a' * 64, 'matrix_archive_sha256': 'b' * 64}
    audit = {'roles': {
        'candidate': {'object_sha256': 'c' * 64, 'kernels': {
            'projection': {'full_metadata': {'.name': '_ZCandidateProjection'}},
            'boundary': {'full_metadata': {'.name': '_ZCandidateBoundary'}}}},
        'native': {'kernels': {
            'projection': {'full_metadata': {'.name': '_ZNativeProjection'}},
            'boundary': {'full_metadata': {'.name': '_ZNativeBoundary'}}}}}}
    bindings = {'LIE_SSM_OBJECT': str(out / 'candidate.o'), 'LIE_SSM_OBJECT_SHA256': 'c' * 64,
        'LIE_SSM_INTAKE_FILE': str(out / 'numerical-images/ISA-audit.json'),
        'LIE_SSM_INTAKE_SHA256': 'd' * 64, 'LIE_SSM_NATIVE_ARCHIVE': str(root / 'inputs/native.a'),
        'LIE_SSM_NATIVE_ARCHIVE_SHA256': 'a' * 64, 'LIE_SSM_MATRIX_ARCHIVE': str(root / 'inputs/matrix.a'),
        'LIE_SSM_MATRIX_ARCHIVE_SHA256': 'b' * 64, 'LIE_SSM_NATIVE_SYMBOL': '_ZNativeProjection',
        'LIE_SSM_CANDIDATE_SYMBOL': '_ZCandidateProjection', 'LIE_SSM_BOUNDARY_SYMBOL': '_ZNativeBoundary',
        'LIE_SSM_CANDIDATE_BOUNDARY_SYMBOL': '_ZCandidateBoundary'}
    argv = ['-D' + k + '=' + v for k, v in bindings.items()]
    cache = '\n'.join(k + ':UNINITIALIZED=' + v for k, v in bindings.items())
    return contract, audit, bindings, argv, cache


class IndependentReview(unittest.TestCase):
    def test_status_types_cannot_turn_failure_or_skipped_work_into_success(self):
        receipt, case, journal = records()
        reviewer.receipt_contract(receipt, case, journal)
        for key in reviewer.TRUE_FLAGS + reviewer.FALSE_FLAGS + tuple(reviewer.COUNTS):
            bad = copy.deepcopy(receipt)
            bad[key] = 1 if key in reviewer.TRUE_FLAGS else 0 if key in reviewer.FALSE_FLAGS else True
            with self.subTest(key=key), self.assertRaises(ValueError):
                reviewer.receipt_contract(bad, case, journal)
        for key, value in [('actual_exit_code', True), ('actual_exit_code', 1),
                           ('timed_out', True), ('GPU_masked', False),
                           ('model_inference', True), ('future_grant', True)]:
            bad = dict(case);bad[key] = value
            with self.subTest(case_key=key, value=value), self.assertRaises(ValueError):
                reviewer.receipt_contract(receipt, bad, journal)

    def test_each_executed_command_is_required_in_original_order(self):
        receipt, case, journal = records()
        for index in range(len(journal)):
            for defect in ('missing', 'failed', 'boolean_exit', 'timed_out', 'no_argv', 'reordered'):
                bad = copy.deepcopy(journal)
                if defect == 'missing': bad.pop(index)
                elif defect == 'failed': bad[index]['actual_exit_code'] = 3
                elif defect == 'boolean_exit': bad[index]['actual_exit_code'] = False
                elif defect == 'timed_out': bad[index]['timed_out'] = True
                elif defect == 'no_argv': bad[index]['argv'] = []
                else: bad[index], bad[(index + 1) % len(bad)] = bad[(index + 1) % len(bad)], bad[index]
                changed = dict(receipt, journal=bad)
                with self.subTest(index=index, defect=defect), self.assertRaises(ValueError):
                    reviewer.receipt_contract(changed, case, bad)
        with self.assertRaises(ValueError): reviewer.receipt_contract(dict(receipt, journal=[]), case, journal)

    def test_source_inventory_checks_real_bytes_and_refuses_path_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve();p = root / 'source.c';p.write_bytes(b'/* CPU source fixture */')
            rows = {'source.c': {'bytes': p.stat().st_size, 'sha256': reviewer.sha(p)}}
            reviewer.inventory(root, rows)
            for key, value in [('bytes', True), ('bytes', -1), ('sha256', 'z' * 64), ('sha256', '0' * 64)]:
                bad = copy.deepcopy(rows);bad['source.c'][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError): reviewer.inventory(root, bad)
            for name in ('../source.c', str(p), './source.c'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    reviewer.inventory(root, {name: rows['source.c']})
            p.unlink();p.symlink_to(root / 'other.c')
            with self.assertRaises(ValueError): reviewer.inventory(root, rows)

    def test_model_payload_is_refused_before_digesting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for name in ('model.gguf', 'model.safetensors', 'inputs/native.o', 'inputs/native.a'):
                path = root / name;path.parent.mkdir(exist_ok=True);path.write_bytes(b'GGUF CPU refusal fixture')
                row = {'bytes': path.stat().st_size, 'sha256': '0' * 64}
                with self.subTest(name=name), patch.object(reviewer, 'sha') as digest, self.assertRaises(ValueError):
                    reviewer.inventory(root, {name: row})
                digest.assert_not_called()

    def test_actual_command_trees_cannot_be_substituted(self):
        root = Path('/owned/CPU-method-fixture');out = root / 'build'
        journal = route_fixture(root);reviewer.command_routes(journal, root, out)
        for index in range(len(journal)):
            bad = copy.deepcopy(journal);bad[index]['argv'][-1] += '-changed'
            with self.subTest(index=index), self.assertRaises(ValueError): reviewer.command_routes(bad, root, out)
        bad = copy.deepcopy(journal);bad[5]['argv'].append('-DCMAKE_HIP_FLAGS=-ffast-math')
        with self.assertRaises(ValueError): reviewer.command_routes(bad, root, out)

    def test_link_parameters_and_generated_cache_must_bind_every_audited_input(self):
        root = Path('/owned/CPU-method-fixture');out = root / 'build'
        contract, audit, expected, argv, cache = link_fixture(root)
        self.assertEqual(reviewer.link_bindings(argv, cache, root, out, contract, audit, 'd' * 64), expected)
        for index in range(len(argv)):
            for defect in ('missing', 'changed', 'duplicate', 'cache_changed'):
                changed, text = argv.copy(), cache
                if defect == 'missing': changed.pop(index)
                elif defect == 'changed': changed[index] += '-changed'
                elif defect == 'duplicate': changed.append(changed[index])
                else:
                    key = list(expected)[index]
                    text = text.replace(key + ':UNINITIALIZED=' + expected[key], key + ':UNINITIALIZED=other')
                with self.subTest(index=index, defect=defect), self.assertRaises(ValueError):
                    reviewer.link_bindings(changed, text, root, out, contract, audit, 'd' * 64)
        with self.assertRaises(ValueError):
            reviewer.link_bindings(argv, cache + '\n' + cache.splitlines()[0], root, out, contract, audit, 'd' * 64)

    def test_unmasked_review_refuses_before_any_input_or_SDK_access(self):
        for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
            env = {k: '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')};env[key] = '0'
            with self.subTest(key=key), patch.dict(os.environ, env), patch.object(reviewer, 'inventory') as inspect, \
                 patch.object(reviewer, 'read') as read, self.assertRaises(ValueError):
                reviewer.review('/unused', '/unused', '/unused', '/unused')
            inspect.assert_not_called();read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
