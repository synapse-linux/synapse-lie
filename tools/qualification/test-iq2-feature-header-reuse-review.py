# SPDX-License-Identifier: MIT
"""Protocol/borrowed-argument negatives; no fabricated GPU numerical pass."""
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
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value
legacy=module('same_feature_test_fixture',HERE/'test-iq2-feature-wave-output-review.py')
half=module('header_reuse_reader',HERE/'review-iq2-feature-header-reuse.py')
feature=half.scope.feature

def rows():
    data=legacy.rows()
    next(x for x in data if 'binding'in x)['binding']='iq2-feature-header-reuse-real-graph-v1'
    return data

def check(data,**kwargs):
    return feature.graph_contract(data,legacy.routes,legacy.symbols,128,
        control_features=128,same_feature_variant='header-reuse',**kwargs)

class HeaderReuseReviewTests(unittest.TestCase):
    def test_full_graph_protocol_and_every_argument(self):
        result=check(rows())
        self.assertEqual((result['nodes'],result['explicit_arguments'],result['edges']),(192,2304,191))
        for node in(0,1,96,97):
            for index in range(12):
                data=rows();next(x for x in data if x.get('graph_node')==node)['arguments'][index]^=1
                with self.subTest(node=node,argument=index),self.assertRaises(ValueError):check(data)
        for node,field,value in [(0,'grid',[10,1,1]),(96,'grid',[10,1,1]),
                (97,'candidate',True),(96,'symbol',legacy.symbols['native128']),
                (96,'block',[128,1,1]),(96,'dynamic_lds',1)]:
            data=rows();next(x for x in data if x.get('graph_node')==node)[field]=value
            with self.subTest(node=node,field=field),self.assertRaises(ValueError):check(data)

    def test_variant_boundaries_reject_other_protocols(self):
        with self.assertRaises(ValueError):check(legacy.rows())
        with self.assertRaises(ValueError):feature.graph_contract(rows(),legacy.routes,legacy.symbols,128,control_features=128)
        for value in('',None,True,'header-reuse-v2'):
            with self.assertRaises(ValueError):feature.comparison_protocol(128,value)
        with self.assertRaises(ValueError):feature.comparison_protocol(64,'header-reuse')
        data=rows();next(x for x in data if 'binding'in x)['candidate_features']=64
        with self.assertRaises(ValueError):check(data)

    def test_gather_and_variant_forwarded_to_real_numerical_reader(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)/'owned-run'/'gather1';root.mkdir(parents=True)
            raw=json.dumps(dict(label='owned-run',case_gather_modes={'gather0':0,'gather1':1})).encode()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text(json.dumps(dict(workload='scope-only',gather_mode=1))+'\n')
            digest=hashlib.sha256(raw).hexdigest()
            with patch.object(feature,'check',side_effect=RuntimeError('Numerics absent'))as reader:
                with self.assertRaisesRegex(RuntimeError,'Numerics absent'):half.check(root,digest)
                reader.assert_called_once_with(root,digest,control_features=128,gather=1,same_feature_variant='header-reuse')

    def test_missing_numerics_cli_fails(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)/'owned-run'/'gather0';root.mkdir(parents=True)
            raw=json.dumps(dict(label='owned-run',case_gather_modes={'gather0':0,'gather1':1},
                schema='synapse-lie.iq2-feature-header-reuse-mixed.v1',model_inference=False,
                control_features=128,candidate_features=128,candidate_tile_rows=128,
                staged_sha256={})).encode()
            (root/'plan.json').write_bytes(raw)
            (root/'fixture.jsonl').write_text(json.dumps(dict(workload='scope-only',gather_mode=0))+'\n')
            child=subprocess.run(['python3',str(HERE/'review-iq2-feature-header-reuse.py'),str(root),
                hashlib.sha256(raw).hexdigest()],capture_output=True,text=True)
            self.assertEqual(child.returncode,1)
            self.assertFalse(json.loads((root/'independent-review.json').read_text())['passed'])

if __name__=='__main__':unittest.main()
