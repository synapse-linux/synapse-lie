# SPDX-License-Identifier: MIT
"""Reject synthetic graph metadata faults; never fabricate numerical arrays."""
import ast
import copy
import importlib.util
from pathlib import Path
import subprocess
import csv
import hashlib
import json
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value
legacy=module('legacy_graph_fixture',HERE/'test-iq2-feature-wide-review.py')
review=module('wave_graph_reader',HERE/'review-iq2-feature-wide.py')
wave=module('wave_output_reader',HERE/'review-iq2-feature-wave-output.py')
routes=legacy.routes
symbols=legacy.symbols

def rows():
    data=legacy.graph_rows(128)
    for row in data:
        if 'graph_node'in row and row['tile_rows']==128:
            row['grid'][0]=5
        if 'binding'in row:
            row.update(binding='iq2-feature-wave-output-real-graph-v1',
                control_features=128,candidate_features=128)
    return data

def check(data,**kwargs):
    return review.graph_contract(data,routes,symbols,128,control_features=128,**kwargs)

class WaveOutputReviewTests(unittest.TestCase):
    def test_actual_r523_metadata_modes_and_all_existing_guards(self):
        base=ROOT/'evidence/q2-ar-prefill-recovery-20261019/r523-iq2-feature-wave-output-component'
        actual=base/'lie-q2-iq2-feature-wave-output-20261028-r523'
        if not actual.exists():self.skipTest('Actual R523 evidence is not locally collected')
        plan=json.loads((actual/'plan.json').read_text())
        for mode in(0,1):
            logs=[json.loads(x)for x in(actual/f'gather{mode}'/'fixture.jsonl').read_text().splitlines()]
            cases,graph=review.metadata(logs,routes,plan['real_route_data_sha256'],
                plan['symbols'],128,control_features=128,gather=mode)
            self.assertEqual(len(cases),435);self.assertEqual(graph['explicit_arguments'],2304)
            for wrong in(1-mode,False,float(mode),2):
                with self.subTest(mode=mode,wrong=wrong),self.assertRaises(ValueError):
                    review.metadata(logs,routes,plan['real_route_data_sha256'],
                        plan['symbols'],128,control_features=128,gather=wrong)
            bad=copy.deepcopy(logs);next(x for x in bad if x.get('route')is True)['gather_mode']=1-mode
            with self.assertRaises(ValueError):
                review.metadata(bad,routes,plan['real_route_data_sha256'],
                    plan['symbols'],128,control_features=128,gather=mode)

    def test_validated_gather_reaches_full_numerical_reader(self):
        import unittest.mock
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)/'owned-run'/'gather1';root.mkdir(parents=True)
            raw=json.dumps(dict(label='owned-run',case_gather_modes={'gather0':0,'gather1':1})).encode()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text(json.dumps(dict(workload='scope-only',gather_mode=1))+'\n')
            digest=hashlib.sha256(raw).hexdigest()
            # Assert the actual call contract,not a fabricated numerical pass.
            with unittest.mock.patch.object(wave.feature,'check',side_effect=RuntimeError('Numerics deliberately absent'))as reader:
                with self.assertRaisesRegex(RuntimeError,'Numerics deliberately absent'):wave.check(root,digest)
                reader.assert_called_once_with(root,digest,control_features=128,gather=1)

    def test_frozen_gather_scope_only(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)/'owned-run'/'gather0';root.mkdir(parents=True)
            plan=dict(label='owned-run',case_gather_modes={'gather0':0,'gather1':1})
            raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw)
            digest=hashlib.sha256(raw).hexdigest()
            log=root/'fixture.jsonl';log.write_text(json.dumps(dict(workload='metadata-only',gather_mode=0))+'\n')
            self.assertEqual(wave.gather_scope(root,digest),0)
            for value in(1,False,2):
                log.write_text(json.dumps(dict(workload='metadata-only',gather_mode=value))+'\n')
                with self.assertRaises(ValueError):wave.gather_scope(root,digest)
            log.write_text('')
            with self.assertRaises(ValueError):wave.gather_scope(root,digest)
            with self.assertRaises(ValueError):wave.gather_scope(root,'0'*64)

    def test_full_graph_and_protocol_separation(self):
        data=rows();result=check(data)
        self.assertEqual(result['nodes'],192)
        self.assertEqual(result['explicit_arguments'],2304)
        self.assertEqual(result['edges'],191)
        self.assertEqual(result['native_wide_output_features_per_CTA'],128)
        self.assertEqual(result['native_tail_output_features_per_CTA'],64)
        with self.assertRaises(ValueError):review.graph_contract(data,routes,symbols,128)
        with self.assertRaises(ValueError):check(legacy.graph_rows(128))
        with self.assertRaises(ValueError):review.graph_contract(data,routes,symbols,64,control_features=128)

    def test_every_argument_in_each_role(self):
        for node in(0,1,96,97):
            for argument in range(12):
                data=rows();next(x for x in data if x.get('graph_node')==node)['arguments'][argument]^=1
                with self.subTest(node=node,argument=argument),self.assertRaises(ValueError):check(data)

    def test_original_grid_and_wrong_numerical_arm(self):
        for node,field,value in [
            (0,'grid',[10,routes[0]['state']['pair_tiles'],1]),
            (96,'grid',[10,routes[0]['state']['pair_tiles'],1]),
            (1,'grid',[5,routes[0]['state']['tail_tiles'],1]),
            (97,'candidate',True),(0,'symbol',symbols['candidate']),
            (96,'symbol',symbols['native128']),(97,'symbol',symbols['candidate']),
            (96,'block',[128,1,1]),(96,'dynamic_lds',4),(0,'arm',True)]:
            data=rows();next(x for x in data if x.get('graph_node')==node)[field]=value
            with self.subTest(node=node,field=field),self.assertRaises(ValueError):check(data)

    def test_spans_schema_types_and_missing_records(self):
        for field,value in [('up',rows()[0]['weights']),('input',rows()[0]['native_output']),
                ('candidate_output',2**64-4),('graph_bank',True),('pair_offset',0)]:
            data=rows();data[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):check(data)
        for field,value in [('control_features',128.0),('candidate_features',64),
                ('binding','iq2-feature-wide-real-graph-v1'),('explicit_arguments',2304.0)]:
            data=rows();next(x for x in data if 'binding'in x)[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):check(data)
        for key in('graph_bank','graph_node','graph_edge','binding'):
            data=rows();del data[next(i for i,x in enumerate(data)if key in x)]
            with self.subTest(key=key),self.assertRaises(ValueError):check(data)

    def test_numerical_oracles_and_timing_remain_exact(self):
        path='tools/qualification/review-iq2-real-route.py'
        old=subprocess.check_output(['git','show','788585f3d:'+path],cwd=ROOT,text=True)
        funcs=lambda s:{n.name:ast.dump(n)for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
        before,after=funcs(old),funcs((ROOT/path).read_text())
        for name in('arrays','timings','route_metadata','profile'):
            self.assertEqual(before[name],after[name],name)

    def test_profile_roles_geometry_and_signed_closure(self):
        names=dict(parent='void RoutedIq2FixedBoundsKernel<64>()',
            carry='void RoutedIq2FeatureWideKernel<128>()',
            candidate='void RoutedIq2WaveOutputKernel<128>()')
        data=[]
        for i in range(192):
            arm=i//96;ordinal=(i%96)//2;wide=i%2==0
            role=('candidate'if arm else'carry')if wide else'parent'
            duration=11 if role=='candidate'else 9
            data.append(dict(Kernel_Name=names[role],Start_Timestamp=i*20,End_Timestamp=i*20+duration,
                Workgroup_Size_X=256,Workgroup_Size_Y=1,Workgroup_Size_Z=1,
                Grid_Size_X=256*(5 if wide else 10),
                Grid_Size_Y=routes[ordinal]['state']['pair_tiles'if wide else'tail_tiles'],Grid_Size_Z=1))
        with tempfile.TemporaryDirectory()as directory:
            path=Path(directory)/'kernel_trace.csv'
            def write(rows):
                with path.open('w',newline='')as f:
                    writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(rows)
            write(data);out=wave.profile(path,routes,names)
            self.assertEqual(out['closure_residual_ns'],0)
            self.assertEqual(out['delta_ns']['wide'],96)
            self.assertEqual(out['delta_ns']['tail'],0)
            for node,field,value in [(0,'Grid_Size_X',2560),(1,'Grid_Size_X',1280),
                    (96,'Kernel_Name',names['carry']),(97,'Kernel_Name',names['candidate']),
                    (1,'Start_Timestamp',0),(96,'End_Timestamp',0)]:
                changed=copy.deepcopy(data);changed[node][field]=value;write(changed)
                with self.subTest(node=node,field=field),self.assertRaises(ValueError):wave.profile(path,routes,names)
            write(data[:-1])
            with self.assertRaises(ValueError):wave.profile(path,routes,names)
            changed=copy.deepcopy(data);changed[96]['Kernel_Name']='void RoutedIq2WaveOutputKernel<64>()'
            write(changed)
            with self.assertRaises(ValueError):wave.profile(path,routes,names)

if __name__=='__main__':unittest.main()
