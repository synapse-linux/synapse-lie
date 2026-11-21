# SPDX-License-Identifier: MIT
"""Measure the effect of changing one prefill expert while holding the history fixed."""
import hashlib
import json
import math
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_mini_sqlite_frontiers import EV, SOURCES, check_window, read, require, sha, verified_receipts
from audit_mini_sqlite_router import FUSED_WINDOW, GRAPH_WINDOW
from sqlite_router_review import load_row

WINDOW = ('mini-sqlite-router-transfer-20261121-r1311',
          '0efe4f9364a83fb76a977f22c0475ff54e8a01fe029918452080a33de43880be')
END, USE = 248046, 5272


def intervention(control, transfer, native):
    gap = [n-c for n,c in zip(native,control,strict=True)]
    move = [t-c for t,c in zip(transfer,control,strict=True)]
    gap_energy = math.fsum(x*x for x in gap)
    d2 = math.fsum((g-m)**2 for g,m in zip(gap,move,strict=True))
    return dict(max_abs_change=max(map(abs,move)),native_distance_before=math.sqrt(gap_energy),
                native_distance_after=math.sqrt(d2),
                projection_onto_native_gap=math.fsum(g*m for g,m in zip(gap,move,strict=True))/gap_energy
                if gap_energy else None)


def sampler_outcome(file, sampler, breakers, history, target):
    size=248320
    data = file.read_bytes()
    raw=load_row(file.parent,file.name,size)
    adjusted, opts=sampler['adjust'](sampler['f32'](data), None,sampler['u32'](history[-64:]),
                                      sampler['opts'](allowed=11,mult=5.359375),breakers,size)
    ranked,count=sampler['distributions'](adjusted,opts,size)
    probabilities={r.token:r.value for r in ranked[:count]}
    require(math.isclose(math.fsum(probabilities.values()),1,abs_tol=1e-12,rel_tol=0),'filtered mass')
    return dict(end_turn_probability=probabilities.get(END,0),target_token=target,
                target_probability=probabilities.get(target,0),stop_minus_use_logit=raw[END]-raw[USE],
                eligible=count,logits_sha256=sha(file)),probabilities


def check_transfer_window():
    root, plan, session, receipt = verified_receipts(*WINDOW, strong_passed=False, workload_passed=True)
    strong = read(root/'strong-closure.json')
    require(strong['commands']==[dict(role=role,actual_exit_code=0) for role in ('preflight','workload','review')]
            and strong['error_type']=='RuntimeError'
            and receipt['strong_sha256']=='254b949f1f1ea73068102bea741cc4d0f31042e069b6d47f0b34eea965655045',
            'original keeper failure')
    original = root/'review_capture.py'
    require(sha(original)=='391be072c2e8444988b2ebdf2a412e7192a2861112c2adaa3f81005a85e53aa8','frozen reviewer')
    remote = read(root/'independent-review.json')
    # Sorted JSON puts router-weights.f32 last in the original hash loop.
    wrong = sha(root/'capture/terminal-native/router-weights.f32')
    require(remote['passed'] and remote['plan_sha256']==wrong and wrong!=receipt['plan_sha256'],'failed receipt binding')
    source=original.read_bytes()
    loop=b"for file,pin in p['router_input_pins'].items():"
    use=b"expected=pin if case=='cold' else"
    require(source.count(loop)==source.count(use)==1,'exact reviewed correction')
    fixed=source.replace(loop,loop.replace(b',pin',b',file_pin')).replace(use,use.replace(b'=pin',b'=file_pin'))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        corrected=path/'review_capture.py'
        corrected.write_bytes(fixed)
        for name,script,expected_pin in [('original',original,wrong),('corrected',corrected,receipt['plan_sha256'])]:
            result=path/(name+'.json')
            args=['import runpy,sys; sys.path.insert(0,sys.argv[2]); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")',
                  str(script),str(root),receipt['plan_sha256'],str(result)]
            subprocess.run([sys.executable,'-B','-c',*args],check=True,capture_output=True)
            require(read(result)==dict(remote,plan_sha256=expected_pin),name+' review replay')
    receipt.update(original_strong_passed=False,original_review_exit=0,original_review_bound_to_plan=False,
                   original_review_reported_sha256=wrong,replayed_review_bound_to_plan=True,
                   recovered_reviewer_sha256=hashlib.sha256(fixed).hexdigest())
    return root,plan,session,receipt


def main():
    cap,p,_,receipt=check_transfer_window()
    cold,cold_p,_,cold_receipt=check_window(*GRAPH_WINDOW)
    fused,_,_,fused_receipt=check_window(*FUSED_WINDOW)
    term,term_p,_,term_receipt=check_window(*SOURCES[-1][:3])
    require(p['protected_plan_sha256']==FUSED_WINDOW[1]
            and p['previous_release_sha256']==fused_receipt['release_sha256'],'release chain')
    turn=read(term/'terminal.case.json')
    physical=read(cap/'terminal.case.json')
    require(turn.pop('restore_prompt_tokens')==2048 and turn==physical
            and dict(turn,prefix_ids=[])==read(cap/'cold.case.json'),'original case')
    for prev in (term_p,cold_p):
        require(all(prev[k]==p[k] for k in ('model_assets','generation_controls','external_runtime',
                                            'reference_module_paths')),'profile or runtime mismatch')
    sampler_path=EV/'mini-headless-paired-stop-20261119-r1245/interpret.py'
    require(sha(sampler_path)=='d0be535bb5a6e55816c976b93fd358469eda1afd5b3246ae1f3968e4db32857e','sampler binding')
    sampler,breakers=runpy.run_path(str(sampler_path))['sampler']()
    measurements={}
    for case,target in [('cold',turn['prefix_ids'][0]),('terminal',END)]:
        control, transfer = (cap/'capture'/(case+'-'+m) for m in ('self','native'))
        donor = cold/'capture/lie-router' if case=='cold' else term/'capture/lie-terminal'
        baseline = fused/'capture/reference-router' if case=='cold' else term/'capture/reference-terminal'
        history = turn['prompt_ids']+(turn['prefix_ids'] if case=='terminal' else [])
        lhs=load_row(control,'router-selected.i32',10,'i')
        rhs=load_row(transfer,'router-selected.i32',10,'i')
        require(lhs[:9]==rhs[:9] and lhs[9]==471 and rhs[9]==386,'swap readback')
        for name in ('router-input.f32','router-logits.f32','router-weights.f32'):
            require(sha(control/name)==sha(transfer/name),'unexpected transfer side effect')
        endpoints={}
        for stage, fn in [('self',control/'target-logits.f32'),('swap',transfer/'target-logits.f32'),
                          ('native',donor/'forced-frontier.f32')]:
            endpoints[stage]=sampler_outcome(fn,sampler,breakers,history,target)
        self_p,swap_p=(endpoints[k][1] for k in ('self','swap'))
        rows=sorted(baseline.glob('activation-*.f32'))
        require(len(rows)==96 and all(sha(f)==sha(control/f.name) for f in rows)
                and sha(control/'target-logits.f32')==sha(baseline/'target-logits.f32'),'self-write control')
        changed=[f.name for f in rows if sha(f)!=sha(transfer/f.name)]
        endpoints_numeric={}
        for layer in (16,17,18,46,47):
            file=f'activation-{layer:02}-ffn.f32'
            # Native terminal history diagnostics archived the final residual only.
            n_file=donor/file
            if not n_file.exists() and layer==47:
                n_file=donor/'final-head-input.f32'
            if n_file.is_file():
                endpoints_numeric[str(layer)]=intervention(load_row(control,file,10240),load_row(transfer,file,10240),
                                                            load_row(donor,n_file.name,10240))
        measurements[case]=dict(physical_position=len(history)-1,forced_continuation_tokens=len(history)-5176,
                                 affected_activation_rows=len(changed),first_changed_row=next(iter(changed),None),
                                 original_tenth_weight=load_row(control,'router-weights.f32',10)[9],
                                 probabilities={k:v[0] for k,v in endpoints.items()},
                                 sampler_total_variation=math.fsum(abs(self_p.get(i,0)-swap_p.get(i,0))
                                                                   for i in self_p.keys()|swap_p.keys())/2,
                                 residual_comparison=endpoints_numeric)
    return dict(task='sqlite-with-gcov',turn=8,intervention_position=5175,intervention_block=17,
                slot_one_based=10,from_expert=471,to_expert=386,original_task_retries=0,
                task_quality_measured=False,windows=[term_receipt,cold_receipt,fused_receipt,receipt],
                checkpoints=measurements)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
