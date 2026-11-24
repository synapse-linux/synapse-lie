# SPDX-License-Identifier: MIT
"""Native graph binding and retained changed-coefficient bit refusals."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
def module(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
review=module('tap_review','review-ssm-q8-tap-cache.py')
fixture=module('tap_fixture','test-ssm-scale-register-review.py')
arrays=review.original.arrays

def logs():
    rows,old=fixture.logs(1)
    symbols=dict(parent='_ZDenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1E',
        candidate='_ZDenseF16SsmTapCacheKernelILi256ELi128ELi2ELi8ELi1E',boundary='_ZSsmConvBoundaryKernel')
    renames={v:symbols[k]for k,v in old.items()}
    for row in rows:
        if 'scale_register'in row:row['tap_cache']=1;del row['scale_register']
        for key in('native','candidate','boundary','name'):
            if key in row and row[key]in renames:row[key]=renames[row[key]]
    return rows,symbols

def payload():
    return b''.join(struct.pack('<40960f',*((((i*17+p*7)%129)-64)/256.0 for i in range(40960)))for p in range(3))

class TapCacheReview(unittest.TestCase):
    def test_full_native_graph_and_refusals(self):
        rows,symbols=logs();before=copy.deepcopy(rows)
        proof=arrays.log_check(rows,False,tap_cache=True,expected_symbols=symbols)
        self.assertEqual(before,rows);self.assertEqual(len(proof['pairs']),8)
        for defect in('grid','block','name','short_ABI','missing_condition','variant'):
            bad=copy.deepcopy(rows);node=next(x for x in bad if x.get('ssm_compact_node')==2)
            if defect=='grid':node['grid']=[16,128,1]
            elif defect=='block':node['block']=[512,1,1]
            elif defect=='name':node['name']=symbols['parent']
            elif defect=='short_ABI':node['argument_hex']=node['argument_hex'][:6]
            elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad)if 'conditioning_round'in x))
            else:next(x for x in bad if 'tap_cache'in x)['tap_cache']=2
            with self.subTest(defect=defect),self.assertRaises(AssertionError):
                arrays.log_check(bad,False,tap_cache=True,expected_symbols=symbols)
        with self.assertRaises(AssertionError):arrays.log_check(rows,False,tap_cache=True,q8_address=2,expected_symbols=symbols)

    def test_every_changed_coefficient_bit_and_extent(self):
        raw=payload();proof=review.coefficients_check(raw)
        self.assertEqual(proof['coefficient_values'],122880)
        bad=bytearray(raw);bad[163840+37]^=1
        for x in(raw[:-1],raw+b'0',bytes(bad),raw[:163840]*3,raw[163840:327680]+raw[:163840]+raw[327680:]):
            with self.assertRaises(AssertionError):review.coefficients_check(x)

    def test_exact_schema_and_original_oracle_dispatch(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);_,symbols=logs()
            p=dict(schema=review.SCHEMA,function_symbols=symbols)
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            (root/'arrays.bin.gz.coefficients.bin').write_bytes(payload())
            with patch.object(review.original,'check',return_value=dict(passed=True))as call:
                result=review.check(root,hashlib.sha256(raw).hexdigest())
                self.assertTrue(result['passed']);call.assert_called_once_with(root,hashlib.sha256(raw).hexdigest(),schema=review.SCHEMA)
            (root/'arrays.bin.gz.coefficients.bin').unlink()
            with self.assertRaises(FileNotFoundError):review.check(root,hashlib.sha256(raw).hexdigest())

if __name__=='__main__':unittest.main()
