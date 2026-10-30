# SPDX-License-Identifier: MIT
"""Actual tile-grid, immutable numeric-oracle and schema/ABI rejection tests."""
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
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
review=module('tile128_review','review-ssm-q8-tile128.py')
fixture=module('tile128_fixture','test-ssm-scale-register-review.py')
dispatch=module('tile128_dispatch','test-ssm-reviewer-dispatch.py')
arrays=review.original.arrays

def logs():
    rows,old=fixture.logs(1)
    symbols=dict(parent='_ZDenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1E',
        candidate='_ZDenseF16SsmQ8Tile128KernelILi128ELi128ELi2ELi4ELi2E',
        boundary='_ZSsmConvBoundaryKernel')
    renamed={v:symbols[k]for k,v in old.items()}
    for row in rows:
        if 'scale_register'in row:row['tile128']=1;del row['scale_register']
        for key in('native','candidate','boundary','name'):
            if key in row and row[key]in renamed:row[key]=renamed[row[key]]
        if 'ssm_compact_node'in row or 'ssm_compact_timing_node'in row:
            identity=row.get('ssm_compact_node',row.get('ssm_compact_timing_node'))
            stage=identity%2;arm=row.get('arm',identity//2)
            if stage==0:row['grid']=[16,128 if arm else 64,1]
    return rows,symbols

class Tile128Review(unittest.TestCase):
    def test_actual_geometry_full_ABI_and_all_samples(self):
        rows,symbols=logs();before=copy.deepcopy(rows)
        result=arrays.log_check(rows,False,tile128=True,expected_symbols=symbols)
        self.assertEqual(rows,before)
        self.assertEqual(result['captured_graph']['actual_feature_grid_verified'],[64,128])
        self.assertFalse(result['captured_graph']['retained_logs_modified'])
        self.assertEqual(result['captured_graph']['argument_values'],38)
        self.assertEqual(result['captured_graph']['timing_argument_values'],114)
        self.assertEqual(len(result['pairs']),8)
        for defect in('old_grid','transposed_grid','wrong_parent_grid','wrong_block',
                      'short_ABI','attention','wrong_name','missing_node',
                      'missing_condition','missing_full_array_check','wrong_variant'):
            bad=copy.deepcopy(rows)
            node=next(x for x in bad if x.get('ssm_compact_node')==2)
            if defect=='old_grid':node['grid']=[16,64,1]
            elif defect=='transposed_grid':node['grid']=[32,128,1]
            elif defect=='wrong_parent_grid':next(x for x in bad if x.get('ssm_compact_node')==0)['grid']=[16,128,1]
            elif defect=='wrong_block':node['block']=[512,1,1]
            elif defect=='short_ABI':node['argument_hex']=node['argument_hex'][:6]+node['argument_hex'][9:11]
            elif defect=='attention':node['argument_hex'][11]='01'+'00'*71
            elif defect=='wrong_name':node['name']=symbols['parent']
            elif defect=='missing_node':bad.remove(node)
            elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad)if 'conditioning_round'in x))
            elif defect=='missing_full_array_check':bad.pop(next(i for i,x in enumerate(bad)if 'timing_full_arrays_verified'in x))
            else:next(x for x in bad if 'tile128'in x)['tile128']=2
            with self.subTest(defect=defect),self.assertRaises((AssertionError,StopIteration)):
                arrays.log_check(bad,False,tile128=True,expected_symbols=symbols)
        for ambiguous in(dict(q8_address=2),dict(scale_register=1),dict(small_tile=1)):
            with self.assertRaises(AssertionError):arrays.log_check(rows,False,tile128=True,expected_symbols=symbols,**ambiguous)
        for invalid in(1,0,1.0,None):
            with self.assertRaises(AssertionError):arrays.log_check(rows,False,tile128=invalid,expected_symbols=symbols)

    def test_schema_reaches_original_array_reader(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);_,symbols=logs()
            p=dict(schema=review.SCHEMA,cases=['fixture'],performance_assessed=False,
                operator_performance_planned=True,array_encoding='interleaved-16k-v1',function_symbols=symbols)
            raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text('{"scope_probe":true}\n')
            def inspect(records,group4,**kwargs):
                self.assertEqual(records,[dict(scope_probe=True)]);self.assertFalse(group4)
                self.assertEqual(kwargs,dict(tile128=True,expected_symbols=symbols))
                raise dispatch.ReachedArrayPhase
            with patch.object(arrays,'log_check',side_effect=inspect),self.assertRaises(dispatch.ReachedArrayPhase):
                arrays.check(root,hashlib.sha256(raw).hexdigest())
            with patch.object(review.original,'check',return_value=dict(passed=True))as original:
                self.assertTrue(review.check(root,hashlib.sha256(raw).hexdigest())['passed'])
                original.assert_called_once_with(root,hashlib.sha256(raw).hexdigest(),schema=review.SCHEMA)
            for key in('parent','candidate','boundary'):
                bad=copy.deepcopy(p);bad['function_symbols'][key]='_ZWrongSelectedFunction'
                raw=json.dumps(bad).encode();(root/'plan.json').write_bytes(raw)
                with self.assertRaises(AssertionError):review.check(root,hashlib.sha256(raw).hexdigest())

    def test_full_numeric_and_original_graph_oracles_stay_literal(self):
        before=subprocess.check_output(['git','show','f02c1757b:tools/qualification/review-ssm-wave16.py'],cwd=HERE.parents[1],text=True)
        now=(HERE/'review-ssm-wave16.py').read_text()
        functions=lambda s:{n.name:ast.dump(n,include_attributes=False)for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(before),functions(now)
        for name in set(a)-{'check','log_check'}:self.assertEqual(a[name],b[name],name)
        marker=" witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]"
        self.assertEqual(before[before.index(marker):],now[now.index(marker):])

if __name__=='__main__':unittest.main()
