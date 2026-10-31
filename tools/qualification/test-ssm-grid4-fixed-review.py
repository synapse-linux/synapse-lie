# SPDX-License-Identifier: MIT
"""Reject false full-token selection, graph identity and timing attribution."""
import ast
import copy
import hashlib
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


review = module('full_tokens_review', 'review-ssm-grid4-fixed.py')
old = module('scale_fixture', 'test-ssm-scale-register-review.py')
storage_fixture = module('full_storage_fixture', 'test-ssm-register-b-review.py')
arrays = review.original.arrays


def logs():
    rows, symbols = old.logs(1)
    old_parent = symbols['parent']
    symbols['parent'] = old_parent.replace('DenseF16GEMMKernel','DenseF16SsmLdsColourKernel')
    for row in rows:
        for key in ['native','name']:
            if row.get(key)==old_parent:row[key]=symbols['parent']
    candidate = '_ZDenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'
    previous = symbols['candidate']
    symbols['candidate'] = candidate
    for row in rows:
        if 'scale_register' in row:
            row['grid4_fixed'] = row.pop('scale_register')
            row['candidate_selected'] = row['rows'] == 2048
        for key in ['candidate', 'name']:
            if row.get(key) == previous:
                row[key] = candidate
        if row.get('complete') is True:
            row['refusals'] = 25
    return rows, symbols


class Grid4FixedReview(unittest.TestCase):
    def test_exact_full_selection_and_separate_native_tail_controls(self):
        rows, symbols = logs()
        result = arrays.log_check(rows, False, full_tokens=True, fixed_rows_variant="grid4_fixed", expected_symbols=symbols)
        self.assertEqual(result['captured_graph']['argument_values'], 38)
        self.assertEqual(result['captured_graph']['timing_argument_values'], 114)
        self.assertEqual(len(result['pairs']), 8)
        self.assertEqual(sum(r.get('candidate_selected') is True for r in rows), 5)
        self.assertEqual(sum(r.get('candidate_selected') is False for r in rows), 6)
        for defect in ['claim_partial', 'hide_full', 'wrong_refusals', 'short_ABI',
                       'wrong_rows', 'wrong_name', 'wrong_attention',
                       'missing_condition', 'drop_slow_pair', 'unclosed_output',
                       'integer_selection', 'boolean_variant']:
            bad = copy.deepcopy(rows)
            node = next(r for r in bad if r.get('ssm_compact_node') == 2)
            if defect == 'claim_partial':
                next(r for r in bad if r.get('case') == 0)['candidate_selected'] = True
            elif defect == 'hide_full':
                next(r for r in bad if r.get('case') == 5)['candidate_selected'] = False
            elif defect == 'wrong_refusals':
                bad[-1]['refusals'] = 19
            elif defect == 'short_ABI':
                node['argument_hex'] = node['argument_hex'][:6] + node['argument_hex'][9:11]
            elif defect == 'wrong_rows':
                node['argument_hex'][3] = (2047).to_bytes(8, 'little').hex()
            elif defect == 'wrong_name':
                node['name'] = symbols['parent']
            elif defect == 'wrong_attention':
                node['argument_hex'][11] = '01' + '00' * 71
            elif defect == 'missing_condition':
                bad.pop(next(i for i, r in enumerate(bad) if 'conditioning_round' in r))
            elif defect == 'drop_slow_pair':
                bad.pop(next(i for i, r in enumerate(bad) if r.get('timing_round') == 7))
            elif defect == 'integer_selection':
                next(r for r in bad if r.get('case') == 5)['candidate_selected'] = 1
            elif defect == 'boolean_variant':
                next(r for r in bad if r.get('case') == 5)['grid4_fixed'] = True
            else:
                bad[-1]['archive_closed'] = False
            with self.subTest(defect=defect), self.assertRaises((AssertionError, StopIteration)):
                arrays.log_check(bad, False, full_tokens=True, fixed_rows_variant="grid4_fixed", expected_symbols=symbols)
        for wrong in [1, 0, None, 'true']:
            with self.assertRaises(AssertionError):
                arrays.log_check(rows, False, full_tokens=wrong, fixed_rows_variant="grid4_fixed", expected_symbols=symbols)
        with self.assertRaises(AssertionError):
            arrays.log_check(rows, False, full_tokens=True, fixed_rows_variant="grid4_fixed", register_b=True, expected_symbols=symbols)

    def test_schema_reaches_unchanged_full_array_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, symbols = logs()
            p = dict(schema=review.SCHEMA, cases=['fixture'], comparison_id=1,
                     performance_assessed=False, operator_performance_planned=True,
                     array_encoding='interleaved-16k-v1',
                     function_symbols=symbols)
            raw = json.dumps(p).encode()
            (root / 'plan.json').write_bytes(raw)
            (root / 'fixture.jsonl').write_text('{"scope_probe":true}\n')

            class ReachedArrayPhase(Exception):
                pass

            def inspect(records, group4, **kwargs):
                self.assertEqual(records, [dict(scope_probe=True)])
                self.assertFalse(group4)
                self.assertEqual(kwargs, dict(full_tokens=True, fixed_rows_variant="grid4_fixed", expected_symbols=symbols))
                raise ReachedArrayPhase

            with patch.object(arrays, 'log_check', side_effect=inspect), self.assertRaises(ReachedArrayPhase):
                arrays.check(root, hashlib.sha256(raw).hexdigest())
            for field, value in [('performance_assessed', True),
                                 ('performance_assessed', 0),
                                 ('operator_performance_planned', False),
                                 ('operator_performance_planned', 1)]:
                wrong = dict(p, **{field: value})
                raw = json.dumps(wrong).encode()
                (root / 'plan.json').write_bytes(raw)
                with self.subTest(field=field, value=value), self.assertRaises(AssertionError):
                    arrays.check(root, hashlib.sha256(raw).hexdigest())
            for bad in [0, 2, True, 1.0]:
                wrong = dict(p, comparison_id=bad)
                raw = json.dumps(wrong).encode()
                (root / 'plan.json').write_bytes(raw)
                with self.assertRaises(AssertionError):
                    review.check(root, hashlib.sha256(raw).hexdigest())

    def test_loaded_image_and_changed_graph_inputs_still_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p, _, witnesses, write = storage_fixture.fixture(root)
            _, symbols = logs()
            p.update(schema=review.SCHEMA, comparison_id=1, function_symbols=symbols,
                     performance_assessed=False, operator_performance_planned=True)
            raw = json.dumps(p).encode()
            (root / 'plan.json').write_bytes(raw)
            want = hashlib.sha256(raw).hexdigest()
            with patch.object(arrays, 'check', return_value=dict(exact_bits=True)) as reached:
                result = review.check(root, want)
                self.assertTrue(result['native_tail_controls_not_private_qualification'])
                self.assertEqual(result['private_full_array_cases'], 5)
                reached.assert_called_once_with(root, want)
                for field, value in [('q8_hex', 'changed-weight'),
                                     ('input_hex', witnesses[28]['input_hex'])]:
                    bad = copy.deepcopy(witnesses)
                    bad[32][field] = value
                    write(bad)
                    with self.subTest(field=field), self.assertRaises(AssertionError):
                        review.check(root, want)
                write(witnesses)
                with self.assertRaises(AssertionError):
                    review.check(root, '0' * 64)
                image = root / 'loaded-images/loaded-candidate-storage.hsaco'
                image.write_bytes(b'corrupted')
                with self.assertRaises(AssertionError):
                    review.check(root, want)

    def test_numerical_oracles_remain_bytewise_original_ast(self):
        source = subprocess.check_output(
            ['git', 'show', 'f6b1b00ed:tools/qualification/review-ssm-wave16.py'],
            cwd=HERE.parents[1], text=True)
        before = {n.name: ast.dump(n) for n in ast.parse(source).body
                  if isinstance(n, ast.FunctionDef)}
        now = {n.name: ast.dump(n) for n in ast.parse((HERE / 'review-ssm-wave16.py').read_text()).body
               if isinstance(n, ast.FunctionDef)}
        for name in ['header_check', 'required_store_check', 'chunk_check', 'pair_check',
                     'witness_check', 'timing_check', 'conditioning_check',
                     'compact_bindings', 'compact_spans', 'compact_nodes', 'compact_edges',
                     'compact_graph_check']:
            self.assertEqual(before[name], now[name], name)


if __name__ == '__main__':
    unittest.main()
