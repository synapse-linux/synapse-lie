#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check schema dispatch before the large archived-array phase of review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'ssm_review', Path(__file__).with_name('review-ssm-wave16.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class ReachedArrayPhase(Exception):
    pass


class SchemaDispatch(unittest.TestCase):
    @staticmethod
    def compact_logs(variant='compact_q8'):
        symbols=dict(parent='_Znative',candidate='_Zcompact',boundary='_Zboundary')
        arms=[[0x100000000*(i+1)for i in range(6)],
              [0x100000000*(i+1)for i in range(4)]+[0x700000000,0x800000000]]
        logs=[dict(case=i,rows=n,graph=7<=i<10,mismatched_values=0,
                   guards=True,required_stores=True,arrays=2,**{variant:1})
              for i,n in enumerate(review.ROWS)]
        logs.append(dict(dispatch_graph=True,kernel_nodes=4,block256=4,
                         block512=0,distinct_projection_functions=2))
        logs.append(dict(ssm_compact_binding=True,native=symbols['parent'],
                         candidate=symbols['candidate'],boundary=symbols['boundary'],
                         arms=arms,rows=2048))
        def append_nodes(bindings,timing_arm=None):
            key='ssm_compact_node'if timing_arm is None else'ssm_compact_timing_node'
            for identity in reversed(range(len(bindings)*2)):
                chain,stage=divmod(identity,2);arm=chain if timing_arm is None else timing_arm
                w,x,c,h,q,v=bindings[chain]
                if stage:
                    args=[struct.pack('<Q',p)for p in [q,c,h,v]]
                    args+=[struct.pack('<I',p)for p in [2048,review.C,review.M]]
                else:
                    args=[struct.pack('<Q',p)for p in [w,x,q,2048,review.M,2560]]
                    args+=[struct.pack('<Q',p)for p in ([c,v]if arm else[0,0,0,c,v])]
                    if not arm:args.append(bytes(72))
                node={key:identity,'name':symbols['boundary'if stage else'candidate'if arm else'parent'],
                      'grid':[40,64,3]if stage else[16,64,1],'block':[256,1,1],
                      'dynamic_lds':0,'argument_hex':[x.hex()for x in args]}
                if timing_arm is not None:node['arm']=timing_arm
                logs.append(node)
        append_nodes(arms)
        logs.extend(dict(ssm_compact_edge=True,**{'from':a,'to':z})
                    for a,z in [(2,3),(0,1),(1,2)])
        for arm in range(2):
            banks=[]
            for bank in range(3):
                q=(12+arm*6+bank*2)*0x100000000
                banks.append([(9+bank)*0x100000000]+arms[0][1:4]+[q,q+0x100000000])
            logs.append(dict(ssm_compact_timing_binding=arm,native=symbols['parent'],
                             candidate=symbols['candidate'],boundary=symbols['boundary'],
                             banks=banks,rows=2048))
            append_nodes(banks,arm)
            logs.extend(dict(ssm_compact_timing_edge=True,arm=arm,**{'from':i,'to':i+1})
                        for i in reversed(range(5)))
        for i in range(8):
            logs.append(dict(timing_round=i,warmup=i<2,first=i%2,calls=3,
                             native_ms=12.0,candidate_ms=15.0 if i==7 else 12.0))
            logs.append(dict(timing_full_arrays_verified=True,round=i,banks=3,
                             arms=2,reference_case=10,deduplicated_to_retained_full_arrays=True))
        logs.append(dict(complete=True,cases=11,graph_replays=3,refusals=19,
                         closed=True,archive_closed=True,performance_assessed=True))
        return logs,symbols

    def test_register_B_binds_own_schema_variant_and_actual_graphs(self):
        logs,symbols=self.compact_logs('register_b')
        result=review.log_check(logs,False,register_b=True,expected_symbols=symbols)
        self.assertEqual(result['captured_graph']['timing_argument_values'],102)
        self.assertEqual(result['candidate_ms_per_call'],25/6)
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,register_b=True,expected_symbols=symbols)
        node=next(x for x in logs if x.get('ssm_compact_node')==2)
        old=node['argument_hex'][1];node['argument_hex'][1]=node['argument_hex'][0]
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,register_b=True,expected_symbols=symbols)
        node['argument_hex'][1]=old
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            raw=json.dumps(dict(schema='synapse-lie.ssm-register-b-component.v1',
                cases=['fixture'],performance_assessed=True,array_encoding='interleaved-16k-v1',
                function_symbols=symbols)).encode()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text('{"entry_probe":true}\n')
            def inspect(records,group4,**kwargs):
                self.assertEqual(records,[dict(entry_probe=True)])
                self.assertFalse(group4)
                self.assertEqual(kwargs,dict(register_b=True,expected_symbols=symbols))
                raise ReachedArrayPhase
            with patch.object(review,'log_check',side_effect=inspect), self.assertRaises(ReachedArrayPhase):
                review.check(root,hashlib.sha256(raw).hexdigest())

    def test_compact_Q8_requires_actual_ABI_buffers_edges_and_keeps_slow_pair(self):
        logs,symbols=self.compact_logs()
        result=review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        self.assertEqual(result['candidate_ms_per_call'],25/6)
        self.assertEqual(result['captured_graph'],dict(nodes=4,argument_values=34,
                                                     dependency_edges=3,exact_function_symbols=True,
                                                     timing_nodes=12,timing_argument_values=102,timing_edges=10))
        native=next(q for q in logs if q.get('ssm_compact_node')==0)
        candidate=next(q for q in logs if q.get('ssm_compact_node')==2)
        boundary=next(q for q in logs if q.get('ssm_compact_node')==3)
        for node,arg,value in [(native,6,struct.pack('<Q',0x300000000).hex()),
                               (native,11,'00'*64),
                               (candidate,3,struct.pack('<Q',2049).hex()),
                               (candidate,6,native['argument_hex'][0]),
                               (boundary,2,boundary['argument_hex'][1]),
                               (boundary,4,struct.pack('<Q',2048).hex())]:
            old=node['argument_hex'][arg];node['argument_hex'][arg]=value
            with self.subTest(arg=arg),self.assertRaises(AssertionError):
                review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
            node['argument_hex'][arg]=old
        for field,value in [('name',symbols['parent']),('grid',[8,64,1]),
                            ('block',[512,1,1]),('dynamic_lds',16)]:
            old=candidate[field];candidate[field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):
                review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
            candidate[field]=old
        edge=next(q for q in logs if 'ssm_compact_edge'in q)
        old=edge['to'];edge['to']=0
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        edge['to']=old
        binding=next(q for q in logs if 'ssm_compact_binding'in q)
        for slot,value in [(0,binding['arms'][1][0]+16),
                           (4,binding['arms'][0][4]),
                           (5,2**64-2048*review.C*4)]:
            old=binding['arms'][1][slot];binding['arms'][1][slot]=value
            with self.subTest(slot=slot),self.assertRaises(AssertionError):
                review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
            binding['arms'][1][slot]=old
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,register_a=True,expected_symbols=symbols)

    def test_compact_timing_binds_each_actual_bank_and_kernel(self):
        logs,symbols=self.compact_logs()
        timed=next(x for x in logs if x.get('ssm_compact_timing_node')==0 and x['arm']==1)
        for field,value in [('name',symbols['parent']),('arm',0),
                            ('grid',[40,64,3]),('block',[256,True,1])]:
            old=timed[field];timed[field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):
                review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
            timed[field]=old
        other=next(x for x in logs if x.get('ssm_compact_timing_node')==2 and x['arm']==1)
        old=timed['argument_hex'][0];timed['argument_hex'][0]=other['argument_hex'][0]
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        timed['argument_hex'][0]=old
        binding=next(x for x in logs if x.get('ssm_compact_timing_binding')==1)
        old=binding['banks'][1][0];binding['banks'][1][0]=binding['banks'][0][0]
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        binding['banks'][1][0]=old
        edge=next(x for x in logs if 'ssm_compact_timing_edge'in x and x['arm']==0)
        old=edge['to'];edge['to']=0
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)
        edge['to']=old
        review.log_check(logs,False,compact_q8=True,expected_symbols=symbols)

    def test_compact_Q8_schema_reaches_complete_array_oracle(self):
        with tempfile.TemporaryDirectory()as name:
            root=Path(name);_,symbols=self.compact_logs()
            raw=json.dumps(dict(schema='synapse-lie.ssm-compact-q8-component.v1',
                                cases=['fixture'],performance_assessed=True,
                                array_encoding='interleaved-16k-v1',function_symbols=symbols)).encode()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text('{"entry_probe":true}\n')
            def inspect(logs,group4,**kwargs):
                self.assertEqual(logs,[{'entry_probe':True}]);self.assertFalse(group4)
                self.assertEqual(kwargs,dict(compact_q8=True,expected_symbols=symbols))
                raise ReachedArrayPhase
            with patch.object(review,'log_check',side_effect=inspect):
                with self.assertRaises(ReachedArrayPhase):
                    review.check(root,hashlib.sha256(raw).hexdigest())

    def test_complete_array_oracle_rejects_matching_poison_and_nonfinite_stores(self):
        count=review.COUNTS[1];active=1024*review.C
        good=bytearray(b'\xa5'*64+struct.pack('<4080f',*([0.25]*4080)))
        review.chunk_check(good,good,0,active,count)
        for bits,paired in [(0x3e800001,False),(0xa5a5a5a5,True),
                            (0x7fc00000,True),(0x7f800000,True)]:
            bad=bytearray(good);struct.pack_into('<I',bad,64,bits)
            with self.subTest(bits=bits),self.assertRaises(AssertionError):
                review.chunk_check(bad if paired else good,bad,0,active,count)
        raw=review.COUNTS[0];active=1024*review.M;poison=b'\xa5'*16384
        review.chunk_check(poison,poison,(review.G+3*review.M)*4,active,raw)
        for offset in [(review.G+3*review.M+review.C)*4,
                       (review.G+29*review.M)*4]:
            with self.subTest(offset=offset),self.assertRaises(AssertionError):
                review.chunk_check(poison,poison,offset,active,raw)
        with self.assertRaises(AssertionError):
            review.chunk_check(good[:-1],good[:-1],0,1024*review.C,count)

    def test_independent_FP64_witness_rejects_wrong_value_or_scale(self):
        weight=(struct.pack('<e',0.5)+bytes([1]*32))*80
        inputs=struct.pack('<2560e',*([0.25]*2560))
        bits=struct.unpack('<I',struct.pack('<f',320.0))[0]
        w=dict(q8_hex=weight.hex(),input_hex=inputs.hex(),
               parent_bits=bits,candidate_bits=bits)
        review.witness_check(w)
        for change in [dict(candidate_bits=0x7f800000),
                       dict(parent_bits=0,candidate_bits=0),
                       dict(q8_hex=(struct.pack('<e',1.0)+weight[2:]).hex()),
                       dict(input_hex=inputs[:-2].hex())]:
            with self.subTest(change=list(change)),self.assertRaises(AssertionError):
                review.witness_check(w|change)

    def test_review_entry_preserves_legacy_and_new_modes(self):
        modes = [
            ('wave16', (False, False, False, False, False, False, False)),
            ('group4', (True, False, False, False, False, False, False)),
            ('input-late', (False, True, False, False, False, False, False)),
            ('feature-reuse', (False, False, True, False, False, False, False)),
            ('stages', (False, False, False, True, False, False, False)),
            ('stages.v2', (False, False, False, True, False, False, False)),
            ('row-serial', (False, False, False, False, True, False, False)),
            ('token-reuse', (False, False, False, False, False, True, False)),
            ('register-a', (False, False, False, False, False, False, True)),
        ]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'fixture.jsonl').write_text('{"entry_probe":true}\n')
            for schema, flags in modes:
                with self.subTest(schema=schema):
                    variant,_,version=schema.partition('.')
                    raw = json.dumps({
                        'schema': f'synapse-lie.ssm-{variant}-component.{version or "v1"}',
                        'cases': ['fixture'], 'performance_assessed': variant!='stages',
                        'array_encoding': 'interleaved-16k-v1',
                    }).encode()
                    (root / 'plan.json').write_bytes(raw)

                    def inspect(logs, group4, input_late, feature_reuse, stage, row_serial, token_reuse, register_a):
                        self.assertEqual(logs, [{'entry_probe': True}])
                        actual = (group4, input_late, feature_reuse, stage, row_serial, token_reuse, register_a)
                        self.assertTrue(all(type(x) is bool for x in actual))
                        self.assertEqual(actual, flags)
                        raise ReachedArrayPhase

                    with patch.object(review, 'log_check', side_effect=inspect):
                        with self.assertRaises(ReachedArrayPhase):
                            review.check(root, hashlib.sha256(raw).hexdigest())
                        with self.assertRaises(AssertionError):
                            review.check(root, '0' * 64)


    def test_row_serial_requires_distinct_selected_functions_and_keeps_slow_pair(self):
        logs = [dict(case=i, rows=n, graph=7 <= i < 10,
                     mismatched_values=0, guards=True, required_stores=True,
                     arrays=2, a_row_serial=1) for i, n in enumerate(review.ROWS)]
        logs.append(dict(dispatch_graph=True, kernel_nodes=4, block256=4,
                         block512=0, distinct_projection_functions=2))
        for i in range(8):
            logs.append(dict(timing_round=i, warmup=i<2, first=i%2, calls=3,
                             native_ms=12.0, candidate_ms=15.0 if i==7 else 12.0))
            logs.append(dict(timing_full_arrays_verified=True, round=i, banks=3,
                             arms=2, reference_case=10,
                             deduplicated_to_retained_full_arrays=True))
        logs.append(dict(complete=True, cases=11, graph_replays=3, refusals=19,
                         closed=True, archive_closed=True, performance_assessed=True))
        result = review.log_check(logs, False, row_serial=True)
        self.assertEqual(result['candidate_ms_per_call'], 25/6)
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, input_late=True)
        logs[11]['distinct_projection_functions'] = 1
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, row_serial=True)

    def test_token_reuse_checks_actual_smaller_grid_and_retains_slow_pairs(self):
        logs = [dict(case=i, rows=n, graph=7 <= i < 10,
                     mismatched_values=0, guards=True, required_stores=True,
                     arrays=2, token_tile=256) for i, n in enumerate(review.ROWS)]
        logs.append(dict(dispatch_graph=True, kernel_nodes=4, block256=3,
                         block512=1, distinct_projection_functions=2,
                         candidate_grid_x=8, candidate_grid_y=64))
        for i in range(8):
            logs.append(dict(timing_round=i, warmup=i<2, first=i%2, calls=3,
                             native_ms=12.0, candidate_ms=15.0 if i==7 else 12.0))
            logs.append(dict(timing_full_arrays_verified=True, round=i, banks=3,
                             arms=2, reference_case=10,
                             deduplicated_to_retained_full_arrays=True))
        logs.append(dict(complete=True, cases=11, graph_replays=3, refusals=19,
                         closed=True, archive_closed=True, performance_assessed=True))
        result=review.log_check(logs, False, token_reuse=True)
        self.assertEqual(result['candidate_ms_per_call'],25/6)
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, token_reuse=True, feature_reuse=True)
        for field,value in [('candidate_grid_x',16),('candidate_grid_y',32),
                            ('distinct_projection_functions',1),('kernel_nodes',5),
                            ('block256',4),('block512',0)]:
            original=logs[11][field];logs[11][field]=value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                review.log_check(logs, False, token_reuse=True)
            logs[11][field]=original
        logs[0]['token_tile']=128
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, token_reuse=True)

    def test_register_a_requires_distinct_native_geometry_and_does_not_drop_a_slow_pair(self):
        logs=[dict(case=i,rows=n,graph=7<=i<10,mismatched_values=0,
                   guards=True,required_stores=True,arrays=2,register_a=1)
              for i,n in enumerate(review.ROWS)]
        logs.append(dict(dispatch_graph=True,kernel_nodes=4,block256=4,
                         block512=0,distinct_projection_functions=2))
        for i in range(8):
            logs.append(dict(timing_round=i,warmup=i<2,first=i%2,calls=3,
                             native_ms=12.0,candidate_ms=15.0 if i==7 else 12.0))
            logs.append(dict(timing_full_arrays_verified=True,round=i,banks=3,
                             arms=2,reference_case=10,
                             deduplicated_to_retained_full_arrays=True))
        logs.append(dict(complete=True,cases=11,graph_replays=3,refusals=19,
                         closed=True,archive_closed=True,performance_assessed=True))
        self.assertEqual(review.log_check(logs,False,register_a=True)['candidate_ms_per_call'],25/6)
        for field,value in [('distinct_projection_functions',1),('kernel_nodes',5),
                            ('block256',3),('block512',1)]:
            old=logs[11][field];logs[11][field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):
                review.log_check(logs,False,register_a=True)
            logs[11][field]=old
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,row_serial=True)
        with self.assertRaises(AssertionError):
            review.log_check(logs,False,register_a=True,token_reuse=True)

    def test_wave_partition_binds_exact_functions_and_retains_slow_samples(self):
        symbols = dict(parent='_Znative', candidate='_Zpartition')
        logs = [dict(case=i, rows=n, graph=7 <= i < 10, mismatched_values=0,
                     guards=True, required_stores=True, arrays=2, wave_partition=42)
                for i, n in enumerate(review.ROWS)]
        logs.append(dict(dispatch_graph=True, kernel_nodes=4, block256=4,
                         block512=0, distinct_projection_functions=2))
        binding = dict(ssm_wave_partition_binding=True, native=symbols['parent'],
                       candidate=symbols['candidate'], grid=[16,64,1], threads=256,
                       native_partition=[8,1], candidate_partition=[4,2])
        logs.append(binding)
        for i in range(8):
            logs.append(dict(timing_round=i, warmup=i < 2, first=i % 2, calls=3,
                             native_ms=12.0, candidate_ms=15.0 if i == 7 else 12.0))
            logs.append(dict(timing_full_arrays_verified=True, round=i, banks=3,
                             arms=2, reference_case=10,
                             deduplicated_to_retained_full_arrays=True))
        logs.append(dict(complete=True, cases=11, graph_replays=3, refusals=19,
                         closed=True, archive_closed=True, performance_assessed=True))
        result = review.log_check(logs, False, wave_partition=True,
                                  expected_symbols=symbols)
        self.assertEqual(result['candidate_ms_per_call'], 25/6)
        for field, value in [('candidate', symbols['parent']), ('native', '_Zwrong'),
                             ('grid', [8,64,1]), ('threads', 512),
                             ('candidate_partition', [8,1])]:
            original = binding[field]
            binding[field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                review.log_check(logs, False, wave_partition=True,
                                 expected_symbols=symbols)
            binding[field] = original
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, wave_partition=True)
        with self.assertRaises(AssertionError):
            review.log_check(logs, False, register_a=True)

    def test_wave_partition_schema_reaches_the_existing_array_oracle(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            symbols = dict(parent='_Znative', candidate='_Zpartition')
            raw = json.dumps(dict(schema='synapse-lie.ssm-wave-partition-component.v1',
                                  cases=['fixture'], performance_assessed=True,
                                  array_encoding='interleaved-16k-v1',
                                  function_symbols=symbols)).encode()
            (root / 'plan.json').write_bytes(raw)
            (root / 'fixture.jsonl').write_text('{"entry_probe":true}\n')

            def inspect(logs, group4, **kwargs):
                self.assertEqual(logs, [{'entry_probe': True}])
                self.assertFalse(group4)
                self.assertEqual(kwargs, dict(wave_partition=True,
                                             expected_symbols=symbols))
                raise ReachedArrayPhase

            with patch.object(review, 'log_check', side_effect=inspect):
                with self.assertRaises(ReachedArrayPhase):
                    review.check(root, hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    unittest.main()
