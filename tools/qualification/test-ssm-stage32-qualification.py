# SPDX-License-Identifier: MIT
"""CPU-only controls for separate native/CU images and complete operator binding."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

Q = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


composer = module('cu_qualification_composer', Q / 'ssm-stage32-qualification-compose.py')
old = module('cu_retained_fixed_tests', Q / 'test-ssm-grid4-fixed-review.py')


def logs():
    rows, previous = old.logs()
    symbols = dict(parent=previous['candidate'],
                   candidate=previous['candidate'].replace('Grid4Fixed', 'Stage32').replace('KernelILi256ELi128ELi2','KernelILi256ELi128ELi1'),
                   boundary=previous['boundary'],
                   candidate_boundary=previous['boundary'].replace('ConvBoundary', 'Stage32Boundary'))
    renamed = {previous[role]: symbols[role] for role in ('parent', 'candidate', 'boundary')}
    for row in rows:
        for key in ('native', 'candidate', 'boundary', 'name'):
            if row.get(key) in renamed:
                row[key] = renamed[row[key]]
        if 'grid4_fixed' in row:
            row['k32_stage'] = row.pop('grid4_fixed')
        if 'ssm_compact_binding' in row or 'ssm_compact_timing_binding' in row:
            row['candidate_boundary'] = symbols['candidate_boundary']
        if 'ssm_compact_node' in row or 'ssm_compact_timing_node' in row:
            node = row.get('ssm_compact_node', row.get('ssm_compact_timing_node'))
            arm = row.get('arm', node // 2)
            if node % 2 and arm == 1:
                row['name'] = symbols['candidate_boundary']
    return rows, symbols


class CuQualification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.files, cls.proof = composer.compose(composer.inputs())
        for name, raw in cls.files.items():
            (cls.root / name).write_bytes(raw)
        cls.review = module('cu_composed_review', cls.root / 'review-ssm-stage32.py')
        cls.arrays = cls.review.original.arrays

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_full_graph_timing_and_native_tail_scope(self):
        rows, symbols = logs()
        result = self.arrays.log_check(rows, False, full_tokens=True,
                                      fixed_rows_variant='k32_stage', expected_symbols=symbols)
        self.assertEqual(result['captured_graph']['argument_values'], 38)
        self.assertEqual(result['captured_graph']['timing_argument_values'], 114)
        self.assertEqual(len(result['pairs']), 8)
        self.assertEqual(result['conditioning']['complete_calls_per_arm'], 24)
        self.assertEqual(sum(r.get('candidate_selected') is True for r in rows), 5)
        self.assertEqual(sum(r.get('candidate_selected') is False for r in rows), 6)
        for defect in ['old_candidate_boundary', 'candidate_boundary_on_native',
                       'missing_boundary_identity', 'same_boundary_identity',
                       'wrong_projection', 'short_projection_ABI', 'wrong_boundary_pointer',
                       'wrong_boundary_rows', 'wrong_attention', 'wrong_grid',
                       'wrong_dependency', 'missing_condition', 'drop_slow_pair',
                       'claim_partial', 'hide_full', 'wrong_refusals', 'unclosed_output']:
            bad = copy.deepcopy(rows)
            node = next(r for r in bad if r.get('ssm_compact_node') == 3)
            projection = next(r for r in bad if r.get('ssm_compact_node') == 2)
            if defect == 'old_candidate_boundary':
                node['name'] = symbols['boundary']
            elif defect == 'candidate_boundary_on_native':
                next(r for r in bad if r.get('ssm_compact_node') == 1)['name'] = symbols['candidate_boundary']
            elif defect == 'missing_boundary_identity':
                next(r for r in bad if 'ssm_compact_binding' in r).pop('candidate_boundary')
            elif defect == 'same_boundary_identity':
                next(r for r in bad if 'ssm_compact_timing_binding' in r)['candidate_boundary'] = symbols['boundary']
            elif defect == 'wrong_projection':
                projection['name'] = symbols['parent']
            elif defect == 'short_projection_ABI':
                projection['argument_hex'].pop()
            elif defect == 'wrong_boundary_pointer':
                node['argument_hex'][0] = '00' * 8
            elif defect == 'wrong_boundary_rows':
                node['argument_hex'][4] = (2047).to_bytes(4, 'little').hex()
            elif defect == 'wrong_attention':
                projection['argument_hex'][11] = '01' + '00' * 71
            elif defect == 'wrong_grid':
                projection['grid'] = [32, 64, 1]
            elif defect == 'wrong_dependency':
                edge = next(r for r in bad if 'ssm_compact_edge' in r)
                edge['to'] = (edge['to'] + 1) % 4
            elif defect == 'missing_condition':
                bad.pop(next(i for i, r in enumerate(bad) if 'conditioning_round' in r))
            elif defect == 'drop_slow_pair':
                bad.pop(next(i for i, r in enumerate(bad) if r.get('timing_round') == 7))
            elif defect == 'claim_partial':
                next(r for r in bad if r.get('case') == 0)['candidate_selected'] = True
            elif defect == 'hide_full':
                next(r for r in bad if r.get('case') == 5)['candidate_selected'] = False
            elif defect == 'wrong_refusals':
                bad[-1]['refusals'] = 19
            else:
                bad[-1]['archive_closed'] = False
            with self.subTest(defect=defect), self.assertRaises((AssertionError, StopIteration)):
                self.arrays.log_check(bad, False, full_tokens=True,
                                      fixed_rows_variant='k32_stage', expected_symbols=symbols)

    def test_changed_anchors_fail_before_compilation(self):
        inputs = composer.inputs()
        changes = {
            'ssm-wave16-gpu.cpp': ['#if defined(LIE_SSM_GRID8_COMPARISON)',
                                 '{LIE_SCM_CANDIDATE_SYMBOL,LIE_SCM_BOUNDARY_SYMBOL}};'],
            'review-ssm-wave16.py': ["record['boundary']==symbols['boundary']",
                                   "symbols['boundary'if stage else'candidate'if arm else'parent']",
                                   'len(set(symbols.values()))==3'],
            'review-ssm-register-b.py': ["result['parent']['expected_sha256']==result['candidate']['expected_sha256']"],
            'review-ssm-grid4-fixed.py': ['DenseF16SsmLdsColourKernelILi256',
                                        "assert 'SsmConvBoundaryKernel' in symbols['boundary']"],
        }
        for name, anchors in changes.items():
            for anchor in anchors:
                bad = dict(inputs)
                bad[name] = bad[name].replace(anchor.encode(), b'changed_anchor', 1)
                with self.subTest(name=name, anchor=anchor), self.assertRaises(ValueError):
                    composer.compose(bad)
        self.assertTrue(self.proof['reverse_projection_exact'])
        self.assertFalse(self.proof['numerical_values_or_event_scope_changed'])

    def test_schema_dispatch_reaches_original_full_array_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, symbols = logs()
            p = dict(schema=composer.SCHEMA, cases=['fixture'], comparison_id=1,
                     performance_assessed=False, operator_performance_planned=True,
                     array_encoding='interleaved-16k-v1', function_symbols=symbols)
            raw = json.dumps(p).encode()
            (root / 'plan.json').write_bytes(raw)
            (root / 'fixture.jsonl').write_text('{"scope_probe":true}\n')

            class ReachedArrayPhase(Exception):
                pass

            def inspect(records, group4, **kwargs):
                self.assertEqual(records, [dict(scope_probe=True)])
                self.assertFalse(group4)
                self.assertEqual(kwargs, dict(full_tokens=True, fixed_rows_variant='k32_stage',
                                               expected_symbols=symbols))
                raise ReachedArrayPhase

            with patch.object(self.arrays, 'log_check', side_effect=inspect), self.assertRaises(ReachedArrayPhase):
                self.arrays.check(root, hashlib.sha256(raw).hexdigest())

    def test_two_distinct_complete_loaded_images_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p, _, witnesses, write = old.storage_fixture.fixture(root)
            _, symbols = logs()
            p.update(schema=composer.SCHEMA, comparison_id=1, function_symbols=symbols,
                     performance_assessed=False, operator_performance_planned=True)
            image = root / 'loaded-images'
            code = b'CPU-only-distinct-CU-module-identity-fixture'
            (image / 'expected-candidate.hsaco').write_bytes(code)
            (image / 'loaded-candidate-storage.hsaco').write_bytes(code + bytes(8))
            p['loaded_images']['candidate'] = dict(bytes=len(code), sha256=hashlib.sha256(code).hexdigest())
            report = json.loads((image / 'loaded-codeobjects.json').read_text())
            report['memory_objects_observed'] = 2
            report['targets'][1].update(expected_prefix_bytes=len(code), loaded_storage_bytes=len(code) + 8)
            (image / 'loaded-codeobjects.json').write_text(json.dumps(report))
            raw = json.dumps(p).encode()
            (root / 'plan.json').write_bytes(raw)
            want = hashlib.sha256(raw).hexdigest()
            with patch.object(self.arrays, 'check', return_value=dict(exact_bits=True)) as reached:
                result = self.review.check(root, want)
                self.assertTrue(result['native_tail_controls_not_private_qualification'])
                reached.assert_called_once_with(root, want)
                for field, value in [('q8_hex', 'changed-weight'), ('input_hex', witnesses[28]['input_hex'])]:
                    bad = copy.deepcopy(witnesses)
                    bad[32][field] = value
                    write(bad)
                    with self.subTest(field=field), self.assertRaises(AssertionError):
                        self.review.check(root, want)
                write(witnesses)
                for role in ('parent', 'candidate'):
                    target = image / ('loaded-' + role + '-storage.hsaco')
                    original = target.read_bytes()
                    target.write_bytes(b'x' + original[1:])
                    with self.subTest(role=role), self.assertRaises(AssertionError):
                        self.review.check(root, want)
                    target.write_bytes(original)
                for role in ('parent', 'candidate', 'boundary', 'candidate_boundary'):
                    bad = copy.deepcopy(p)
                    bad['function_symbols'][role] = '_Zwrong_old_kernel'
                    changed = json.dumps(bad).encode()
                    (root / 'plan.json').write_bytes(changed)
                    with self.subTest(role=role), self.assertRaises(AssertionError):
                        self.review.check(root, hashlib.sha256(changed).hexdigest())


if __name__ == '__main__':
    unittest.main()
