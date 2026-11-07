# SPDX-License-Identifier: MIT
"""CPU-only reader fixtures; synthetic bytes are not GPU execution evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


reader=load('weight_hint_review_tests','review-q8-weight-cache-hint.py')
toy=load('weight_hint_original_reader_fixtures','test-q8-k-row-pairs-review.py')


class ReaderChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory(prefix='lie-q8-weight-hint-reader-',dir='/tmp')
        cls.root=Path(cls.temporary.name)
        # Use the established exact integer-valued archive producer. It checks
        # the reader, not the real HIP kernel or any model forward.
        toy.toy_archive(cls.root/'arrays.bin.gz')
        cls.symbols=dict(native=reader.identity.CONTROL_SYMBOL,candidate=reader.identity.CANDIDATE_SYMBOL)
        rows,symbols=toy.graph_records()
        for row in rows:
            if 'graph_node'in row:
                row['symbol']=cls.symbols['candidate'if row['arm']else'native']
                if row['arm']==1:row['grid'][0]*=2
        cls.graphs=rows
        cls.timings=[{(k if k!='paired_ms'else'candidate_ms'):v for k,v in r.items()}|
                     dict(conditioning_replays=8)for r in toy.timing_records()]
        cls.logs=[dict(case=i,m=([16384]*5+[13312]*5+[16384]*3)[i],
            changed_graph=i>=10,fp64_max_abs=0)for i in range(13)]+rows+cls.timings+[
            dict(complete=True,cases=13,records=103,graph_replays=3,refusals=21,
                 timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)]
        cls.plan=dict(schema=reader.SCHEMA,graph_symbols=cls.symbols,
            staged_sha256={'reader-input':hashlib.sha256(b'CPU reader input only').hexdigest()},loaded_images={})
        cls.images={};targets=[]
        for role in ('parent','candidate'):
            # Intentionally artificial module bytes test custody comparisons,
            # not an actual code object, loader, GPU, or numerical qualification.
            raw=b'\x7fELFCPU-reader-fixture-'+role.encode()+bytes(100)
            cls.images[role]=raw
            cls.plan['loaded_images'][role]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)+16))
        cls.module_report=dict(passed=True,memory_objects_observed=2,targets=targets)

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def setUp(self):
        self.write_plan(self.plan);self.write_logs(self.logs)
        (self.root/'fixture-exit.json').write_text('{"actual_exit_code":0}')
        (self.root/'reader-input').write_bytes(b'CPU reader input only')
        (self.root/'loaded-codeobjects.json').write_text(json.dumps(self.module_report))
        for role,raw in self.images.items():
            (self.root/('expected-'+role+'.hsaco')).write_bytes(raw)
            (self.root/('loaded-'+role+'-storage.hsaco')).write_bytes(raw+bytes(16))

    def write_plan(self,plan):
        self.raw=json.dumps(plan).encode();(self.root/'plan.json').write_bytes(self.raw)

    def write_logs(self,rows):
        (self.root/'fixture.stdout.jsonl').write_text(''.join(json.dumps(row)+'\n'for row in rows))

    def check(self):return reader.check(self.root,hashlib.sha256(self.raw).hexdigest())

    def test_complete_CPU_fixture_uses_original_oracle(self):
        value=self.check()
        self.assertTrue(value['passed']and value['selected_CU_control'])
        self.assertEqual(value['full_output_pairs'],103)
        self.assertEqual(value['fp64_witnesses'],76)
        self.assertEqual(value['timed_complete_arrays'],168)
        self.assertEqual(value['graph_contract']['candidate_rows_per_CTA'],1)
        self.assertFalse(value['model_inference']or value['quality_assessed'])
        self.assertEqual(reader.common.original.arrays.__code__.co_code,toy.review.arrays.__code__.co_code)
        self.assertEqual(reader.common.original.oracle.__file__,str(HERE/'review-q8-fixed-k.py'))

    def test_stale_role_stage_and_failed_exit_refused(self):
        for label in ('schema','old-WGP','old-CU-candidate','same-roles','stage','exit','plan-hash'):
            with self.subTest(label=label):
                plan=copy.deepcopy(self.plan)
                if label=='schema':plan['schema']='historical-other-scope'
                elif label=='old-WGP':plan['graph_symbols']['native']=reader.identity.ORIGINAL_SYMBOL
                elif label=='old-CU-candidate':plan['graph_symbols']['candidate']=reader.identity.CONTROL_SYMBOL
                elif label=='same-roles':plan['graph_symbols']['native']=reader.identity.CANDIDATE_SYMBOL
                elif label=='stage':plan['staged_sha256']['reader-input']='0'*64
                self.write_plan(plan)
                (self.root/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=1 if label=='exit'else 0)))
                with self.assertRaises(AssertionError):
                    reader.check(self.root,'0'*64 if label=='plan-hash'else hashlib.sha256(self.raw).hexdigest())

    def test_case_protocol_refused_before_arrays(self):
        for field,value in [('case',1),('m',13312),('changed_graph',True),
                            ('fp64_max_abs',float('nan')),('fp64_max_abs',-1)]:
            rows=copy.deepcopy(self.logs);rows[0][field]=value;self.write_logs(rows)
            with self.subTest(field=field,value=value),self.assertRaises(AssertionError):self.check()
        rows=copy.deepcopy(self.logs);rows[-1]['archive_closed']=False;self.write_logs(rows)
        with self.assertRaises(AssertionError):self.check()

    def test_actual_same_geometry_pointer_and_edges(self):
        before=copy.deepcopy(self.graphs)
        self.assertEqual(reader.common.original.graph_contract(self.graphs,self.symbols,64,1)['explicit_pointer_arguments'],42)
        self.assertEqual(self.graphs,before)
        for arm in (0,1):
            for field,value in [('block',[32,1,1]),('grid',[8192,1,1]),('arguments',[1,2,3]),
                                ('dynamic_lds',4),('symbol',reader.identity.ORIGINAL_SYMBOL)]:
                rows=copy.deepcopy(self.graphs)
                next(r for r in rows if r.get('graph_node')=='changed'and r['arm']==arm)[field]=value
                with self.subTest(arm=arm,field=field),self.assertRaises(AssertionError):
                    reader.common.original.graph_contract(rows,self.symbols,64,1)
        for field in ('graph_node','graph_bank','graph_edge'):
            rows=copy.deepcopy(self.graphs);del rows[next(i for i,r in enumerate(rows)if field in r)]
            with self.subTest(field=field),self.assertRaises(AssertionError):
                reader.common.original.graph_contract(rows,self.symbols,64,1)

    def test_conditioning_order_and_distinct_complete_modules(self):
        before=copy.deepcopy(self.timings)
        self.assertEqual(reader.common.original.timing(self.timings,True)['16384']['measured_pairs'],12)
        self.assertEqual(self.timings,before)
        for field,value in [('conditioning_replays',0),('calls',95),('first',1),
                            ('warmup',True),('candidate_ms',float('inf'))]:
            rows=copy.deepcopy(self.timings);rows[2][field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):reader.common.original.timing(rows,True)
        self.assertEqual(len(reader.common.loaded(self.root,self.plan)),2)
        plan=copy.deepcopy(self.plan);plan['loaded_images']['candidate']['sha256']=plan['loaded_images']['parent']['sha256']
        with self.assertRaises(AssertionError):reader.common.loaded(self.root,plan)
        path=self.root/'loaded-candidate-storage.hsaco';path.write_bytes(b'x'+path.read_bytes()[1:])
        with self.assertRaises(AssertionError):reader.common.loaded(self.root,self.plan)


if __name__=='__main__':unittest.main()
