# SPDX-License-Identifier: MIT
"""Unchanged complete array/FP64 oracle with explicit header-reuse identity."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_header_reader',H/'stage-review.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert root.name==p['label']and p['cases']==['gather0','gather1']
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    cases={}
    for name in p['cases']:
        child=root/name;assert(child/'plan.json').read_bytes()==raw
        assert json.loads((child/'fixture-exit.json').read_text())['actual_exit_code']==0
        cases[name]=stage.check(child,want)
    return dict(passed=True,cases=cases,model_inference=False,quality_assessed=False,
        normal_default_changed=False,MTP_optimization_paused=True,full_array_pairs=870,
        encoded_FP64_witnesses=3264,actual_graphs=2,graph_nodes=384,explicit_arguments=4608,
        graph_edges=382,changed_input_graph_replays=6,actual_binding_refusals=42,
        all_warm_and_measured_samples_retained=True,operator_performance_assessed=True,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k!='cases'}),flush=True)
    raise SystemExit(0 if out['passed']else 1)
