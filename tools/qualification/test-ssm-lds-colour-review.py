# SPDX-License-Identifier: MIT
"""Reject wrong LDS-colour names, graph ABI and stale coefficient payloads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent

def module(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
review=module('input_review','review-ssm-lds-colour.py')
fixture=module('input_fixture','test-ssm-q8-tap-cache-review.py')
arrays=review.original.arrays

def logs():
    rows,old=fixture.logs()
    symbols=dict(old,candidate='_ZDenseF16SsmLdsColourKernelILi256ELi128ELi2ELi8ELi1E')
    for row in rows:
        if 'tap_cache'in row:row['lds_colour']=row.pop('tap_cache')
        for key in ('native','candidate','boundary','name'):
            if row.get(key)==old['candidate']:row[key]=symbols['candidate']
    return rows,symbols

class LdsColourReview(unittest.TestCase):
    def test_actual_array_reader_accepts_planned_schema_before_log_read(self):
        # Exercise the real reader, not the wrapper's mocked dispatch. This is
        # a parser gate only: absent arrays/logs must never become a numeric pass.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            p=dict(schema=review.SCHEMA,cases=['fixture'],
                performance_assessed=False,operator_performance_planned=True,
                array_encoding='interleaved-16k-v1')
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            with self.assertRaises(FileNotFoundError) as failure:
                arrays.check(root,hashlib.sha256(raw).hexdigest())
            self.assertEqual(Path(failure.exception.filename).name,'fixture.jsonl')
            for key,value in (('schema','unknown'),('cases',[]),
                    ('performance_assessed',True),('operator_performance_planned',False),
                    ('operator_performance_planned',1),('array_encoding','unknown')):
                bad=dict(p);bad[key]=value
                raw=json.dumps(bad).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(key=key,value=value),self.assertRaises(AssertionError):
                    arrays.check(root,hashlib.sha256(raw).hexdigest())

    def test_complete_native_graph_and_failures(self):
        rows,symbols=logs();before=copy.deepcopy(rows)
        proof=arrays.log_check(rows,False,lds_colour=True,expected_symbols=symbols)
        self.assertEqual(before,rows);self.assertEqual(len(proof['pairs']),8)
        self.assertEqual(proof['captured_graph']['argument_values'],38)
        self.assertEqual(proof['captured_graph']['timing_argument_values'],114)
        for defect in ('grid','block','name','short_ABI','missing_condition','variant','missing_timing','missing_case'):
            bad=copy.deepcopy(rows);node=next(x for x in bad if x.get('ssm_compact_node')==2)
            if defect=='grid':node['grid']=[16,128,1]
            elif defect=='block':node['block']=[512,1,1]
            elif defect=='name':node['name']=symbols['parent']
            elif defect=='short_ABI':node['argument_hex']=node['argument_hex'][:6]
            elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad)if 'conditioning_round'in x))
            elif defect=='variant':next(x for x in bad if 'lds_colour'in x)['lds_colour']=2
            elif defect=='missing_timing':bad.pop(next(i for i,x in enumerate(bad)if 'timing_round'in x))
            else:bad.pop(next(i for i,x in enumerate(bad)if 'case'in x))
            with self.subTest(defect=defect),self.assertRaises((AssertionError,StopIteration)):
                arrays.log_check(bad,False,lds_colour=True,expected_symbols=symbols)
        with self.assertRaises(AssertionError):arrays.log_check(rows,False,lds_colour=True,tap_cache=True,expected_symbols=symbols)
        for value in (0,1,1.0,'true'):
            with self.subTest(lds_colour=value),self.assertRaises(AssertionError):
                arrays.log_check(rows,False,lds_colour=value,expected_symbols=symbols)

    def test_exact_schema_symbols_and_unmodified_oracle_dispatch(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);_,symbols=logs()
            p=dict(schema=review.SCHEMA,function_symbols=symbols)
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            payload=fixture.payload();(root/'arrays.bin.gz.coefficients.bin').write_bytes(payload)
            with patch.object(review.original,'check',return_value=dict(passed=True))as call:
                proof=review.check(root,hashlib.sha256(raw).hexdigest())
                self.assertTrue(proof['original_values_lds_colour_graph_replay_checked'])
                call.assert_called_once_with(root,hashlib.sha256(raw).hexdigest(),schema=review.SCHEMA)
            for wrong in ('DenseF16SsmTapCacheKernelILi256ELi128ELi2ELi8ELi1E','DenseF16SsmLdsColourKernelILi128ELi128ELi2ELi4ELi2E'):
                bad=copy.deepcopy(p);bad['function_symbols']['candidate']='_Z'+wrong
                raw=json.dumps(bad).encode();(root/'plan.json').write_bytes(raw)
                with self.subTest(symbol=wrong),self.assertRaises(AssertionError):
                    review.check(root,hashlib.sha256(raw).hexdigest())
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            for bad in (payload[:-1],payload+b'0',payload[:163840]*3):
                (root/'arrays.bin.gz.coefficients.bin').write_bytes(bad)
                with self.assertRaises(AssertionError):review.check(root,hashlib.sha256(raw).hexdigest())
            (root/'arrays.bin.gz.coefficients.bin').unlink()
            with self.assertRaises(FileNotFoundError):review.check(root,hashlib.sha256(raw).hexdigest())

if __name__=='__main__':unittest.main()
