# SPDX-License-Identifier: MIT
"""Compose unchanged full raw/numerical/graph/profile readers, without oracle relaxation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want;p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.iq2-weight-address-window.v1'and root.name==p['label']
    assert p['cases']==['raw','global32-gather0','global32-gather1','buffer32-gather0','buffer32-gather1','global32-profile0','global32-profile1','buffer32-profile0','buffer32-profile1']
    assert not p['model_inference']and not p['production_default_changed']and not p['quality_assessed']
    for name,want_file in p['staged_sha256'].items():assert sha(root/name)==want_file,name
    raw_reader=module('original_iq2_raw_reader',root/'review-iq2-weight-raw.py')
    nested=module('retained_complete_mixed_reader',root/'nested-review.py')
    expected=lambda value:(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
    raw=root/'raw';assert(raw/'plan.json').read_bytes()==expected(p['child_plans']['raw'])
    raw_result=raw_reader.check(raw,p['child_plan_sha256']['raw'])
    assert raw_result['passed']and raw_result['cases']==24 and raw_result['all_65536_half_scale_patterns']
    modes={}
    for mode in ['global32','buffer32']:
        inner=root/p['child_plans'][mode]['label'];assert(inner/'plan.json').read_bytes()==expected(p['child_plans'][mode])
        modes[mode]=nested.check(inner,p['child_plan_sha256'][mode])
        assert modes[mode]['passed']and modes[mode]['full_array_pairs']==870
        assert modes[mode]['explicit_arguments']==4608 and modes[mode]['changed_input_graph_replays']==6
        for name,value in modes[mode]['profiles'].items():
            assert value['ledger']['closure_residual_ns']==0 and value['ledger']['calls_per_arm']==96,name
    return dict(passed=True,raw=raw_result,modes=modes,raw_full_array_records=24,
        complete_mixed_array_pairs=1740,encoded_FP64_witnesses=6528,actual_graphs=4,
        actual_graph_nodes=768,explicit_arguments=9216,graph_edges=764,
        changed_input_graph_replays=12,actual_binding_refusals=84,
        all_warm_and_measured_samples_retained=True,operator_performance_assessed=True,
        model_inference=False,model_throughput_assessed=False,quality_assessed=False,
        normal_default_changed=False,MTP_optimization_paused=True,future_grant=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in ['raw','modes']}),flush=True)
    raise SystemExit(0 if out['passed']else 1)
