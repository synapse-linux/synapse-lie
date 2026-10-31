# SPDX-License-Identifier: MIT
"""CPU refusal checks of the one-row scale reader; no GPU evidence or timings."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

review=module('scale_review','review-q8-compact-scales.py')
toy=module('scale_reader_cpu_data','test-q8-k-row-pairs-review.py')

def graphs():
    rows,symbols=toy.graph_records()
    for row in rows:
        if 'graph_node' in row and row['arm']==1:
            row['grid']=[row['grid'][0]*2,1,1]
    return rows,symbols

def timings():
    return [dict((k if k!='paired_ms' else 'candidate_ms',v)
                 for k,v in row.items())|dict(conditioning_replays=8)
            for row in toy.timing_records()]

class ScaleReaderTests(unittest.TestCase):
    def test_one_row_actual_graph_and_original_protocols(self):
        rows,symbols=graphs()
        result=review.original.graph_contract(rows,symbols,64,1)
        self.assertEqual(result['candidate_rows_per_CTA'],1)
        self.assertEqual(result['explicit_pointer_arguments'],42)
        with self.assertRaises(AssertionError):review.original.graph_contract(rows,symbols)
        old,symbols=toy.graph_records()
        with self.assertRaises(AssertionError):review.original.graph_contract(old,symbols,64,1)
        for field,value in [('grid',[8192,1,1]),('block',[128,1,1]),
                ('arguments',[1,2,3]),('dynamic_lds',4),('symbol','unselected-sibling')]:
            bad=copy.deepcopy(rows)
            next(x for x in bad if x.get('graph_node')=='changed' and x['arm']==1)[field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):
                review.original.graph_contract(bad,symbols,64,1)
        for value in (0,3,True,1.0):
            with self.assertRaises(AssertionError):review.original.graph_contract(rows,symbols,64,value)

    def test_equal_conditioning_and_all_samples(self):
        rows=timings();original=copy.deepcopy(rows)
        result=review.original.timing(rows,True)
        self.assertEqual(rows,original)
        for m in ('16384','13312'):
            self.assertEqual(result[m]['measured_pairs'],12)
            self.assertEqual(len(result[m]['all_pairs']),14)
            self.assertTrue(all(x['conditioning_replays']==8 for x in result[m]['all_pairs']))
        for field,value in [('conditioning_replays',0),('conditioning_replays',8.0),
                ('candidate_ms',float('inf')),('candidate_ms',0),('warmup',True),
                ('first',1),('calls',95)]:
            bad=copy.deepcopy(rows);bad[2][field]=value
            with self.subTest(field=field,value=value),self.assertRaises(AssertionError):
                review.original.timing(bad,True)
        with self.assertRaises(AssertionError):review.original.timing(rows)
        with self.assertRaises(AssertionError):review.original.timing(toy.timing_records(),True)
        with self.assertRaises(AssertionError):review.original.timing(rows[:-1],True)

    def test_flat_complete_loaded_module_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);code=b'complete-common-native-and-private-module';targets=[]
            wanted=dict(bytes=len(code),sha256=hashlib.sha256(code).hexdigest())
            for role in ('parent','candidate'):
                (root/f'expected-{role}.hsaco').write_bytes(code)
                (root/f'loaded-{role}-storage.hsaco').write_bytes(code+bytes(32))
                targets.append(dict(name=role,expected_prefix_bytes=len(code),loaded_storage_bytes=len(code)+32))
            (root/'loaded-codeobjects.json').write_text(json.dumps(dict(
                passed=True,memory_objects_observed=1,targets=targets)))
            plan={'loaded_images':{r:wanted for r in ('parent','candidate')}}
            self.assertEqual(len(review.original.loaded(root,plan,'')),2)
            (root/'loaded-candidate-storage.hsaco').write_bytes(b'x'+code[1:]+bytes(32))
            with self.assertRaises(AssertionError):review.original.loaded(root,plan,'')

    def test_archive_oracle_is_original_ast(self):
        before=subprocess.check_output(['git','show',
            '17eb2bc19:tools/qualification/review-q8-k-row-pairs.py'],cwd=HERE.parents[1],text=True)
        functions=lambda source:{x.name:ast.dump(x) for x in ast.parse(source).body
                                  if isinstance(x,ast.FunctionDef)}
        self.assertEqual(functions(before)['arrays'],
                         functions((HERE/'review-q8-k-row-pairs.py').read_text())['arrays'])

    def test_plan_schema_symbols_staged_digest_and_actual_exit(self):
        base=dict(schema=review.SCHEMA,graph_symbols={
            'native':'mul_mat_vec_q8_k_cooperative',
            'candidate':'mul_mat_vec_q8_k_compact_scales'},staged_sha256={})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
            for defect in ('schema','native','candidate','stage','exit'):
                p=copy.deepcopy(base)
                if defect=='schema':p['schema']='synapse-lie.q8-k-row-pairs-component.v1'
                elif defect in ('native','candidate'):p['graph_symbols'][defect]='unselected-sibling'
                elif defect=='stage':
                    (root/'fixture').write_bytes(b'changed')
                    p['staged_sha256']['fixture']=hashlib.sha256(b'original').hexdigest()
                raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(defect=defect),self.assertRaises(AssertionError):
                    review.check(root,hashlib.sha256(raw).hexdigest())
            with self.assertRaises(AssertionError):review.check(root,'0'*64)

    def test_wrapper_pins_one_row_conditioned_actual_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=dict(schema=review.SCHEMA,graph_symbols={
                'native':'mul_mat_vec_q8_k_cooperative',
                'candidate':'mul_mat_vec_q8_k_compact_scales'},staged_sha256={})
            raw=json.dumps(p).encode();want=hashlib.sha256(raw).hexdigest()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
            # Only reader wiring is mocked. The archive/graph/timing readers
            # above and the original full-array adversaries run independently.
            value=dict(timing={'16384':dict(paired_ms_per_call=1,
                all_pairs=[dict(paired_ms=96)])})
            with patch.object(review.original,'check',return_value=value) as call:
                result=review.check(root,want)
            call.assert_called_once_with(root,want,component_schema=review.SCHEMA,
                candidate_threads=64,candidate_rows=1,conditioned=True,
                transcript_name='fixture.stdout.jsonl',loaded_subdir='')
            self.assertEqual(result['timing']['16384']['candidate_ms_per_call'],1)
            self.assertEqual(result['timing']['16384']['all_pairs'][0]['candidate_ms'],96)

    def test_publication_scope_refuses_old_candidate_and_binds_actual_reader(self):
        schema='synapse-lie.q8-scale-publication-component.v1'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=dict(schema=schema,graph_symbols={
                'native':'mul_mat_vec_q8_k_cooperative',
                'candidate':'mul_mat_vec_q8_k_compact_scales'},staged_sha256={})
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            with self.assertRaises(AssertionError):review.check(root,hashlib.sha256(raw).hexdigest())
            p['graph_symbols']['candidate']='mul_mat_vec_q8_k_scale_publication'
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
            with patch.object(review.original,'check',return_value=dict(timing={}))as call:
                review.check(root,want)
            call.assert_called_once_with(root,want,component_schema=schema,
                candidate_threads=64,candidate_rows=1,conditioned=True,
                transcript_name='fixture.stdout.jsonl',loaded_subdir='')

    def test_local_owner_scope_rejects_previous_candidates(self):
        schema='synapse-lie.q8-local-owner-component.v1'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=dict(schema=schema,graph_symbols={
                'native':'mul_mat_vec_q8_k_cooperative',
                'candidate':'mul_mat_vec_q8_k_compact_scales'},staged_sha256={})
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
            for old in ['mul_mat_vec_q8_k_compact_scales','mul_mat_vec_q8_k_scale_publication','unselected-sibling']:
                p['graph_symbols']['candidate']=old
                raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(old=old),self.assertRaises(AssertionError):
                    review.check(root,hashlib.sha256(raw).hexdigest())
            p['graph_symbols']['candidate']='mul_mat_vec_q8_k_local_owner'
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
            with patch.object(review.original,'check',return_value=dict(timing={}))as call:
                review.check(root,want)
            call.assert_called_once_with(root,want,component_schema=schema,
                candidate_threads=64,candidate_rows=1,conditioned=True,
                transcript_name='fixture.stdout.jsonl',loaded_subdir='')

    def test_paired_transport_scope_and_no_sibling_substitution(self):
        schema='synapse-lie.q8-k-paired-transport-component.v1'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=dict(schema=schema,graph_symbols={
                'native':'mul_mat_vec_q8_k_cooperative',
                'candidate':'mul_mat_vec_q8_k_paired_transport'},staged_sha256={})
            (root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
            for wrong in ['mul_mat_vec_q8_k_compact_scales','mul_mat_vec_q8_k_scale_publication',
                          'mul_mat_vec_q8_k_local_owner','mul_mat_vec_q8_k_weight_buffer']:
                bad=copy.deepcopy(p);bad['graph_symbols']['candidate']=wrong
                raw=json.dumps(bad).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(wrong=wrong),self.assertRaises(AssertionError):
                    review.check(root,hashlib.sha256(raw).hexdigest())
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
            with patch.object(review.original,'check',return_value=dict(timing={}))as call:
                review.check(root,want)
            call.assert_called_once_with(root,want,component_schema=schema,
                candidate_threads=64,candidate_rows=1,conditioned=True,
                transcript_name='fixture.stdout.jsonl',loaded_subdir='')

if __name__=='__main__':unittest.main()
