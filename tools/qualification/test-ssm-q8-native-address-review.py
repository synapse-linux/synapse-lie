# SPDX-License-Identifier: MIT
"""Address scope must retain full arrays, original numerics and exact graph ABI."""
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
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
review=module('q8_address_review','review-ssm-q8-native-address.py')
fixture=module('scale_fixture','test-ssm-scale-register-review.py')
dispatch=module('q8_dispatch_fixture','test-ssm-reviewer-dispatch.py')
arrays=review.original.arrays

def logs(mode):
    rows,symbols=fixture.logs(1)
    for row in rows:
        if 'scale_register' in row:row['q8_address']=mode;del row['scale_register']
    return rows,symbols

class AddressReview(unittest.TestCase):
    def test_complete_ABI_and_conditioned_samples_in_both_modes(self):
        for mode in (1,2):
            rows,symbols=logs(mode)
            result=arrays.log_check(rows,False,q8_address=mode,expected_symbols=symbols)
            self.assertEqual(result['captured_graph']['argument_values'],38)
            self.assertEqual(result['captured_graph']['timing_argument_values'],114)
            self.assertEqual(len(result['pairs']),8)
            for defect in ('short_abi','bad_attention','wrong_name','missing_condition','wrong_mode','lost_full_check'):
                bad=copy.deepcopy(rows);node=next(x for x in bad if x.get('ssm_compact_node')==2)
                if defect=='short_abi':node['argument_hex']=node['argument_hex'][:6]+node['argument_hex'][9:11]
                elif defect=='bad_attention':node['argument_hex'][11]='01'+'00'*71
                elif defect=='wrong_name':node['name']=symbols['parent']
                elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad) if 'conditioning_round' in x))
                elif defect=='wrong_mode':next(x for x in bad if 'q8_address' in x)['q8_address']=3
                else:bad.pop(next(i for i,x in enumerate(bad) if 'timing_full_arrays_verified' in x))
                with self.subTest(mode=mode,defect=defect),self.assertRaises((AssertionError,StopIteration)):
                    arrays.log_check(bad,False,q8_address=mode,expected_symbols=symbols)
            with self.assertRaises(AssertionError):arrays.log_check(rows,False,q8_address=mode,scale_register=1,expected_symbols=symbols)
        for invalid in (True,False,1.0,-1,3):
            with self.assertRaises(AssertionError):arrays.log_check(rows,False,q8_address=invalid,expected_symbols=symbols)

    def test_new_schema_reaches_the_original_array_reader(self):
        for mode in (1,2):
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);_,symbols=logs(mode)
                p=dict(schema=review.SCHEMA,cases=['fixture'],comparison_id=mode,
                    performance_assessed=False,operator_performance_planned=True,
                    array_encoding='interleaved-16k-v1',function_symbols=symbols)
                raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
                (root/'fixture.jsonl').write_text('{"scope_probe":true}\n')
                def inspect(records,group4,**kwargs):
                    self.assertEqual(records,[dict(scope_probe=True)]);self.assertFalse(group4)
                    self.assertEqual(kwargs,dict(q8_address=mode,expected_symbols=symbols))
                    raise dispatch.ReachedArrayPhase
                with patch.object(arrays,'log_check',side_effect=inspect),self.assertRaises(dispatch.ReachedArrayPhase):
                    arrays.check(root,hashlib.sha256(raw).hexdigest())

    def test_original_numeric_functions_and_full_array_suffix_stay_literal(self):
        before=subprocess.check_output(['git','show','21d682b08:tools/qualification/review-ssm-wave16.py'],cwd=HERE.parents[1],text=True)
        now=(HERE/'review-ssm-wave16.py').read_text()
        functions=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
        a,b=functions(before),functions(now)
        for name in set(a)-{'check','log_check'}:self.assertEqual(a[name],b[name],name)
        marker=" witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]"
        self.assertEqual(before[before.index(marker):],now[now.index(marker):])

if __name__=='__main__':unittest.main()
