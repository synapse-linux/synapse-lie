# SPDX-License-Identifier: MIT
"""Explicit address modes and full borrowed-graph negatives; no fabricated numerics."""
import copy,hashlib,importlib.util,json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
legacy=module('retained_same_shape_tests',HERE/'test-iq2-feature-wave-output-review.py')
reader=module('address_reader',HERE/'review-iq2-weight-address.py')
feature=reader.scope.feature
def graph(mode):
    rows=legacy.rows();next(x for x in rows if 'binding'in x)['binding']='iq2-feature-weight-'+mode+'-real-graph-v1';return rows
class WeightAddressReview(unittest.TestCase):
    def test_actual_graph_each_argument_and_role(self):
        for mode in ['global32','buffer32']:
            check=lambda rows:feature.graph_contract(rows,legacy.routes,legacy.symbols,128,control_features=128,same_feature_variant='weight-'+mode)
            result=check(graph(mode));self.assertEqual((result['nodes'],result['explicit_arguments'],result['edges']),(192,2304,191))
            for node in range(192):
                for argument in range(12):
                    rows=graph(mode);next(x for x in rows if x.get('graph_node')==node)['arguments'][argument]^=1
                    with self.subTest(mode=mode,node=node,argument=argument),self.assertRaises(ValueError):check(rows)
            for old in ['wave-output','half-stage','weight-'+('buffer32'if mode=='global32'else'global32')]:
                with self.subTest(mode=mode,old=old),self.assertRaises(ValueError):feature.graph_contract(graph(mode),legacy.routes,legacy.symbols,128,control_features=128,same_feature_variant=old)
    def test_bound_mode_operator_symbol_and_gather_forwarded(self):
        for mode in ['global32','buffer32']:
            with tempfile.TemporaryDirectory()as directory:
                r=Path(directory)/('owned-'+mode)/'gather1';r.mkdir(parents=True)
                symbol='RoutedIq2Weight'+('Global32'if mode=='global32'else'Buffer32')+'Kernel'
                p=dict(label=r.parent.name,case_gather_modes={'gather0':0,'gather1':1},address_mode=mode,operator='iq2-feature-weight-'+mode+'-real',symbols=dict(candidate=symbol))
                def save(q):
                    raw=json.dumps(q).encode();(r/'plan.json').write_bytes(raw);return hashlib.sha256(raw).hexdigest()
                (r/'fixture.jsonl').write_text(json.dumps(dict(workload='scope-only',gather_mode=1))+'\n')
                with patch.object(feature,'check',side_effect=RuntimeError('Full arrays deliberately absent'))as gate:
                    with self.assertRaisesRegex(RuntimeError,'deliberately absent'):reader.check(r,save(p))
                    gate.assert_called_once_with(r,hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),control_features=128,gather=1,same_feature_variant='weight-'+mode)
                for key,value in [('address_mode',True),('address_mode','global'),('operator','iq2-feature-wave-output-real'),('symbols',dict(candidate='RoutedIq2FeatureWideKernel'))]:
                    q=copy.deepcopy(p);q[key]=value
                    with self.subTest(mode=mode,key=key),self.assertRaises(ValueError):reader.check(r,save(q))
    def test_no_numerics_cli_fails(self):
        with tempfile.TemporaryDirectory()as directory:
            r=Path(directory)/'owned-global32'/'gather0';r.mkdir(parents=True)
            p=dict(label=r.parent.name,case_gather_modes={'gather0':0,'gather1':1},address_mode='global32',operator='iq2-feature-weight-global32-real',symbols=dict(candidate='RoutedIq2WeightGlobal32Kernel'),schema='synapse-lie.iq2-feature-weight-global32-mixed.v1',model_inference=False,control_features=128,candidate_features=128,candidate_tile_rows=128,staged_sha256={})
            raw=json.dumps(p).encode();(r/'plan.json').write_bytes(raw);(r/'fixture.jsonl').write_text(json.dumps(dict(workload='scope-only',gather_mode=0))+'\n')
            call=subprocess.run(['python3',str(HERE/'review-iq2-weight-address.py'),str(r),hashlib.sha256(raw).hexdigest()],capture_output=True,text=True)
            self.assertEqual(call.returncode,1);self.assertFalse(json.loads((r/'independent-review.json').read_text())['passed'])
if __name__=='__main__':unittest.main()
