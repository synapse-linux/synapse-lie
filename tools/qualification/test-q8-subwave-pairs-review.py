# SPDX-License-Identifier: MIT
"""CPU adversaries of geometry/module adaptation; no fabricated GPU result."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

here = Path(__file__).resolve().parent


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, here / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


review = module('subwave_review', 'review-q8-subwave-pairs.py')
toy = module('original_reader_toy', 'test-q8-k-row-pairs-review.py')


class SubwaveReaderTests(unittest.TestCase):
    def test_actual_role_geometry_and_no_evidence_mutation(self):
        rows, symbols = toy.graph_records()
        for node in rows:
            if 'graph_node' in node and node['arm'] == 1:
                node['block'] = [32, 1, 1]
        before = copy.deepcopy(rows)
        result = review.graph_contract(rows, symbols)
        self.assertEqual(result['candidate_threads'], 32)
        self.assertEqual(result['explicit_pointer_arguments'], 42)
        self.assertEqual(rows, before)
        for arm in (0, 1):
            for field, value in [('block', [64 if arm else 32, 1, 1]),
                                 ('block', [32 if arm else 64, 2, 1]),
                                 ('grid', [1, 1, 1]), ('arguments', [1, 2, 3]),
                                 ('dynamic_lds', 4), ('symbol', 'wrong-sibling')]:
                bad = copy.deepcopy(rows)
                next(x for x in bad if x.get('graph_node') == 'changed' and x['arm'] == arm)[field] = value
                with self.subTest(arm=arm, field=field), self.assertRaises(AssertionError):
                    review.graph_contract(bad, symbols)
        for key in ('graph_node', 'graph_bank', 'graph_edge'):
            bad = copy.deepcopy(rows)
            del bad[next(i for i, row in enumerate(bad) if key in row)]
            with self.assertRaises(AssertionError):
                review.graph_contract(bad, symbols)

    def test_original_arrays_and_conditioning_owner(self):
        rows = [{(k if k != 'paired_ms' else 'candidate_ms'): v for k, v in row.items()} |
                dict(conditioning_replays=8) for row in toy.timing_records()]
        before = copy.deepcopy(rows)
        result = review.original.timing(rows, True)
        self.assertEqual(rows, before)
        self.assertEqual(result['16384']['measured_pairs'], 12)
        for field, value in [('conditioning_replays', 0), ('calls', 95),
                             ('first', 1), ('warmup', True), ('candidate_ms', float('inf'))]:
            bad = copy.deepcopy(rows)
            bad[2][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                review.original.timing(bad, True)
        self.assertEqual(review.original.arrays.__name__, 'arrays')
        self.assertEqual(review.original.oracle.__file__, str(here / 'review-q8-fixed-k.py'))

    def test_distinct_complete_module_roles_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, targets = {'loaded_images': {}}, []
            for role, prefix in (('parent', b'parent'), ('candidate', b'candidate')):
                raw = b'\x7fELF' + prefix + bytes(100)
                (root / ('expected-' + role + '.hsaco')).write_bytes(raw)
                (root / ('loaded-' + role + '-storage.hsaco')).write_bytes(raw + bytes(16))
                plan['loaded_images'][role] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                targets.append(dict(name=role, expected_prefix_bytes=len(raw), loaded_storage_bytes=len(raw) + 16))
            report = dict(passed=True, memory_objects_observed=2, targets=targets)
            (root / 'loaded-codeobjects.json').write_text(json.dumps(report))
            self.assertEqual(len(review.loaded(root, plan)), 2)
            bad = copy.deepcopy(plan)
            bad['loaded_images']['candidate']['sha256'] = bad['loaded_images']['parent']['sha256']
            with self.assertRaises(AssertionError):
                review.loaded(root, bad)
            for value in (False, 1, True):
                changed = copy.deepcopy(report)
                if value is False:
                    changed['passed'] = False
                else:
                    changed['memory_objects_observed'] = value
                (root / 'loaded-codeobjects.json').write_text(json.dumps(changed))
                with self.assertRaises(AssertionError):
                    review.loaded(root, plan)
            (root / 'loaded-codeobjects.json').write_text(json.dumps(report))
            path = root / 'loaded-candidate-storage.hsaco'
            path.write_bytes(b'x' + path.read_bytes()[1:])
            with self.assertRaises(AssertionError):
                review.loaded(root, plan)

    def test_scope_staged_inputs_and_failed_actual_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = dict(schema=review.SCHEMA, graph_symbols={
                'native': 'mul_mat_vec_q8_k_cooperative', 'candidate': 'mul_mat_vec_q8_subwave_pairs'}, staged_sha256={})
            (root / 'fixture-exit.json').write_text('{"actual_exit_code":1}')
            for key in ('schema', 'native', 'candidate', 'stage', 'exit'):
                bad = copy.deepcopy(plan)
                if key == 'schema':
                    bad['schema'] = 'other'
                elif key in ('native', 'candidate'):
                    bad['graph_symbols'][key] = 'unselected'
                elif key == 'stage':
                    (root / 'input').write_bytes(b'changed')
                    bad['staged_sha256']['input'] = hashlib.sha256(b'original').hexdigest()
                raw = json.dumps(bad).encode()
                (root / 'plan.json').write_bytes(raw)
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    review.check(root, hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    unittest.main()
