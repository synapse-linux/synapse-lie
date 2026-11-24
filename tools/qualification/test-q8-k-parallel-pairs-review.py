# SPDX-License-Identifier: MIT
"""CPU-only adversarial graph checks; no GPU output or timing is synthesized."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE=Path(__file__).resolve().parent

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

review=module('parallel_review','review-q8-k-parallel-pairs.py')
toy=module('original_pair_test_data','test-q8-k-row-pairs-review.py')

def parallel_records():
    rows,symbols=toy.graph_records()
    for row in rows:
        if 'graph_node' in row and row['arm']==1:row['block']=[128,1,1]
    return rows,symbols

class ParallelReviewerTests(unittest.TestCase):
    def test_distinct_actual_geometry_and_default(self):
        rows,symbols=parallel_records()
        result=review.original.graph_contract(rows,symbols,128)
        self.assertEqual(result['native_threads'],64)
        self.assertEqual(result['candidate_threads'],128)
        self.assertEqual(result['explicit_pointer_arguments'],42)
        with self.assertRaises(AssertionError):review.original.graph_contract(rows,symbols)
        rows,symbols=toy.graph_records()
        self.assertEqual(review.original.graph_contract(rows,symbols)['threads'],64)
        with self.assertRaises(AssertionError):review.original.graph_contract(rows,symbols,128)

    def test_role_geometry_rejections(self):
        rows,symbols=parallel_records()
        for arm in (0,1):
            for field,value in [('block',[64 if arm else 128,1,1]),
                    ('block',[128 if arm else 64,2,1]),('grid',[1,1,1]),
                    ('arguments',[1,2,3]),('symbol','unselected-sibling'),('dynamic_lds',4)]:
                bad=copy.deepcopy(rows)
                node=next(x for x in bad if x.get('graph_node')=='changed' and x['arm']==arm)
                node[field]=value
                with self.subTest(arm=arm,field=field),self.assertRaises(AssertionError):
                    review.original.graph_contract(bad,symbols,128)
        for threads in (32,96,256,True,128.0):
            with self.assertRaises(AssertionError):review.original.graph_contract(rows,symbols,threads)

    def test_missing_graph_nodes_arguments_edges(self):
        rows,symbols=parallel_records()
        for field in ('graph_node','graph_bank','graph_edge'):
            bad=copy.deepcopy(rows)
            del bad[next(i for i,x in enumerate(bad) if field in x)]
            with self.assertRaises(AssertionError):review.original.graph_contract(bad,symbols,128)
        bad=copy.deepcopy(rows)
        next(x for x in bad if 'graph_node' in x)['arguments'].pop()
        with self.assertRaises(AssertionError):review.original.graph_contract(bad,symbols,128)

    def test_archive_oracle_timing_and_loaded_checker_unchanged(self):
        root=HERE.parents[1]
        before=subprocess.check_output(['git','show',
            '575f05cd7:tools/qualification/review-q8-k-row-pairs.py'],cwd=root,text=True)
        after=(HERE/'review-q8-k-row-pairs.py').read_text()
        functions=lambda text:{x.name:ast.dump(x) for x in ast.parse(text).body
                               if isinstance(x,ast.FunctionDef)}
        old,new=functions(before),functions(after)
        self.assertEqual(old['arrays'],new['arrays'])
        # The new one-row experiment adds explicit conditioning/image-directory
        # parameters. Existing saved protocols keep their original defaults.
        reference={'__file__':str(HERE/'review-q8-k-row-pairs.py'),
                   '__name__':'saved_pair_reference'}
        exec(compile(before,reference['__file__'],'exec'),reference)
        rows=toy.timing_records()
        self.assertEqual(reference['timing'](rows),review.original.timing(rows))
        rows,symbols=toy.graph_records()
        self.assertEqual(reference['graph_contract'](rows,symbols),
                         review.original.graph_contract(rows,symbols))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);image=root/'loaded-images';image.mkdir()
            code=b'unchanged-default-loaded-image';targets=[]
            wanted=dict(bytes=len(code),sha256=hashlib.sha256(code).hexdigest())
            for role in ('parent','candidate'):
                (image/f'expected-{role}.hsaco').write_bytes(code)
                (image/f'loaded-{role}-storage.hsaco').write_bytes(code+bytes(32))
                targets.append(dict(name=role,expected_prefix_bytes=len(code),
                                    loaded_storage_bytes=len(code)+32))
            (image/'loaded-codeobjects.json').write_text(json.dumps(dict(
                passed=True,memory_objects_observed=1,targets=targets)))
            plan={'loaded_images':{r:wanted for r in ('parent','candidate')}}
            self.assertEqual(reference['loaded'](root,plan),
                             review.original.loaded(root,plan))

    def test_plan_schema_symbol_stage_exit_and_digest_gates(self):
        base=dict(schema=review.SCHEMA,graph_symbols={
            'native':'mul_mat_vec_q8_k_cooperative',
            'candidate':'mul_mat_vec_q8_k_parallel_pairs'},staged_sha256={})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'fixture-exit.json').write_text('{"actual_exit_code":1}')
            for change in ('schema','native','candidate','stage','exit'):
                p=copy.deepcopy(base)
                if change=='schema':p['schema']='synapse-lie.q8-k-row-pairs-component.v1'
                elif change in ('native','candidate'):p['graph_symbols'][change]='unselected-sibling'
                elif change=='stage':
                    (root/'fixture').write_bytes(b'changed')
                    p['staged_sha256']['fixture']=hashlib.sha256(b'original').hexdigest()
                raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(change=change),self.assertRaises(AssertionError):
                    review.check(root,hashlib.sha256(raw).hexdigest())
            with self.assertRaises(AssertionError):review.check(root,'0'*64)

if __name__=='__main__':unittest.main()
