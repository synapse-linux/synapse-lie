# SPDX-License-Identifier: MIT
"""CPU-only scale-register dispatch/ABI refusals; original array oracle stays exact."""
import ast,copy,hashlib,importlib.util,json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
def module(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
review=module('small_review','review-ssm-scale-register.py')
old=module('striped_fixture','test-ssm-b-striped-review.py')
dispatch=module('dispatch_fixture','test-ssm-reviewer-dispatch.py')
arrays=review.original.arrays

def logs(mode):
    rows,old_symbols=old.logs()
    native='_ZDenseF16GEMMKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'
    private=lambda bk:f'_ZDenseF16SsmScaleRegisterKernelILi256ELi128ELi{bk}ELi8ELi1E'
    symbols=dict(parent='_ZDenseF16SsmCompactScaleKernelILi256ELi128ELi2ELi8ELi1E'if mode==4 else private(2)if mode==3 else native,
        candidate=private(2 if mode in (1,4)else 4),boundary='_ZSsmConvBoundaryKernel')
    renamed={value:symbols[key]for key,value in old_symbols.items()}
    for x in rows:
        if 'b_striped'in x:x['scale_register']=mode;del x['b_striped']
        for key in ('native','candidate','boundary','name'):
            if key in x and x[key]in renamed:x[key]=renamed[x[key]]
        if 'ssm_compact_node'in x or 'ssm_compact_timing_node'in x:
            identity=x.get('ssm_compact_node',x.get('ssm_compact_timing_node'))
            stage=identity%2;arm=x.get('arm',identity//2)
            if not stage:
                if arm:
                    a=x['argument_hex'];x['argument_hex']=a[:6]+['00'*8]*3+a[6:]+['00'*72]
                x['grid']=[16,64,1]
    return rows,symbols

class ScaleRegisterReview(unittest.TestCase):
    def test_four_modes_full_argument_values_and_all_conditioned_samples(self):
        for mode in (1,2,3,4):
            rows,symbols=logs(mode)
            result=arrays.log_check(rows,False,scale_register=mode,expected_symbols=symbols)
            self.assertEqual(result['captured_graph']['argument_values'],38)
            self.assertEqual(result['captured_graph']['timing_argument_values'],114)
            self.assertEqual(len(result['pairs']),8)
            self.assertEqual(result['conditioning']['graph_replays_per_arm'],8)
            for defect in ('short_abi','wrong_grid','attention','wrong_name','missing_condition','wrong_mode'):
                bad=copy.deepcopy(rows)
                x=next(x for x in bad if x.get('ssm_compact_node')==2)
                if defect=='short_abi':x['argument_hex']=x['argument_hex'][:6]+x['argument_hex'][9:11]
                elif defect=='wrong_grid':x['grid']=[32,128,1]
                elif defect=='attention':x['argument_hex'][11]='01'+'00'*71
                elif defect=='wrong_name':x['name']=symbols['parent']
                elif defect=='missing_condition':bad.pop(next(i for i,x in enumerate(bad)if 'conditioning_round'in x))
                else:next(x for x in bad if 'scale_register'in x)['scale_register']=5
                with self.subTest(mode=mode,defect=defect),self.assertRaises((AssertionError,StopIteration)):
                    arrays.log_check(bad,False,scale_register=mode,expected_symbols=symbols)
            for value in (True,False,1.0,5,-1):
                with self.assertRaises(AssertionError):arrays.log_check(rows,False,scale_register=value,expected_symbols=symbols)

    def test_schema_routes_to_original_full_array_phase(self):
        for mode in (1,2,3,4):
            with tempfile.TemporaryDirectory()as directory:
                root=Path(directory);_,symbols=logs(mode)
                p=dict(schema=review.SCHEMA,cases=['fixture'],comparison_id=mode,
                    performance_assessed=True,array_encoding='interleaved-16k-v1',function_symbols=symbols)
                raw=json.dumps(p).encode();(root/'plan.json').write_bytes(raw)
                (root/'fixture.jsonl').write_text('{"scope_probe":true}\n')
                def inspect(records,group4,**kwargs):
                    self.assertEqual(records,[dict(scope_probe=True)]);self.assertFalse(group4)
                    self.assertEqual(kwargs,dict(scale_register=mode,expected_symbols=symbols))
                    raise dispatch.ReachedArrayPhase
                with patch.object(arrays,'log_check',side_effect=inspect),self.assertRaises(dispatch.ReachedArrayPhase):
                    arrays.check(root,hashlib.sha256(raw).hexdigest())
                for value in (0,5,True,1.0):
                    wrong=dict(p,comparison_id=value);raw=json.dumps(wrong).encode();(root/'plan.json').write_bytes(raw)
                    with self.assertRaises(AssertionError):review.check(root,hashlib.sha256(raw).hexdigest())

    def test_numerical_oracles_remain_original_ast(self):
        source=subprocess.check_output(['git','show','9826473da:tools/qualification/review-ssm-wave16.py'],cwd=HERE.parents[1],text=True)
        before={n.name:ast.dump(n)for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
        now={n.name:ast.dump(n)for n in ast.parse((HERE/'review-ssm-wave16.py').read_text()).body if isinstance(n,ast.FunctionDef)}
        for name in ['header_check','required_store_check','chunk_check','pair_check','witness_check','timing_check','conditioning_check']:
            self.assertEqual(before[name],now[name],name)

if __name__=='__main__':unittest.main()
