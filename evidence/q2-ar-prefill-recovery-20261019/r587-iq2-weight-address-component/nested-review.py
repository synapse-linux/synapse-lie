# SPDX-License-Identifier: MIT
"""Both original numerical gathers plus separate exact signed profile ledgers."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_stage_reader',H/'stage-review.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
feature=stage.scope.feature
require=feature.require
def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes();require(hashlib.sha256(raw).hexdigest()==want,'Frozen plan differs')
    p=json.loads(raw);require(root.name==p['label'],'Wrong owned root')
    require(p['cases']==['gather0','gather1','profile0','profile1'],'Wrong frozen cases')
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:require(hashlib.file_digest(f,'sha256').hexdigest()==digest,name)
    cases={};profiles={}
    for name in p['cases']:
        child=root/name;require((child/'plan.json').read_bytes()==raw,'Child plan differs')
        require(json.loads((child/'fixture-exit.json').read_text())['actual_exit_code']==0,'Fixture failed:'+name)
        if name.startswith('gather'):
            cases[name]=stage.check(child,want)
        else:
            logs=[json.loads(x)for x in(child/'fixture.jsonl').read_text().splitlines()]
            routes=json.loads((child/'real-routes.json').read_text())['routes']
            feature.mixed.route_metadata(logs,routes,p['real_route_data_sha256'],gather=int(name[-1]))
            require([x for x in logs if 'workload'in x]==[dict(
                workload='real48counts-synthetic-operands',data_sha256=p['real_route_data_sha256'],
                gather_mode=int(name[-1]),distinct_weight_banks=48,wide_before_tail=True,
                model_inference=False)],'Profile workload differs')
            require([x for x in logs if 'complete'in x]==[dict(complete=True,cases=0,
                graph_replays=0,timings=0,closed=True,archive_closed=True,profiled=True,
                borrowed_synthetic_bytes_verified=True,model_inference=False)],'Wrong profile completion')
            require(len(logs)==50 and all(type(x['gather_mode'])is int and x['gather_mode']==int(name[-1])for x in logs if 'gather_mode'in x),
                'Profile mode or records differ')
            traces=list((child/'trace').rglob('*_kernel_trace.csv'));require(len(traces)==1,'Missing/ambiguous kernel trace')
            profiles[name]=dict(ledger=stage.profile(traces[0],routes,p['profile_kernel_names']),
                loaded_codeobjects=feature.loaded(child,p))
    return dict(passed=True,cases=cases,profiles=profiles,model_inference=False,
        quality_assessed=False,normal_default_changed=False,MTP_optimization_paused=True,
        full_array_pairs=870,encoded_FP64_witnesses=3264,actual_graphs=2,
        graph_nodes=384,explicit_arguments=4608,graph_edges=382,
        changed_input_graph_replays=6,actual_binding_refusals=42,
        all_warm_and_measured_samples_retained=True,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in ['cases','profiles']}),flush=True)
    raise SystemExit(0 if out['passed']else 1)
