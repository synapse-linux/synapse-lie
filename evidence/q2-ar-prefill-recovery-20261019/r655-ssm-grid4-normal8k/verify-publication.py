# SPDX-License-Identifier: MIT
"""Independently recompute all actual rates and the frozen normal-selection rule."""
from fractions import Fraction
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10),(a,b)
p=read(H/'window-plan.json');root=H/p['label'];r=read(H/'result.json');v=read(H/'verification.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
assert r['passed'] and r['actual_original_model_test'] and v['passed']
assert sha(root/'strong-closure.json')==r['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==r['release_sha256']
assert s['commands']==[dict(case=c,index=i,actual_exit_code=0) for i,c in enumerate(p['cases'])]
assert s['independent_review_exit_code']==0 and r['normal_HC_panel_preserved_both']
assert r['actual_automatic_normal_selection_verified'] and r['no_private_SSM_override']
assert not p['same_binary'] and not p['same_GPU_fatbin_both'] and not p['normal_default_changed']
assert sha(R/p['base_preparation_receipt'])==p['build_receipt_sha256']==r['build_receipt_sha256']
assert r['MTP_paused'] and r['decision']['arbitrary_gain_floor'] is None
assert not r['decision']['posthoc_context_cutoff']
rows=list(csv.DictReader((H/'samples.csv').open()));assert len(rows)==24
measured=[x for x in rows if x['performance_assessed']=='True'];assert len(measured)==16
stem='SSM-GRID4-NORMAL8K-R655'
assert (H/'samples.csv').read_bytes()==(D/(stem+'-SAMPLES.csv')).read_bytes()
assert (H/'context-orders.csv').read_bytes()==(D/(stem+'-ORDERS.csv')).read_bytes()
strata=read(H/'context-orders.json');assert strata['passed'] and len(strata['rows'])==4
assert strata['rows']==r['context_orders'] and not strata['historical_timings_used']
def rate(xs,key,tokens):return Fraction(len(xs)*tokens*10**9,sum(int(x[key]) for x in xs))
deltas={}
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    arms=[rate([x for x in measured if x['candidate']==str(a)],key,tokens) for a in [False,True]]
    close(arms[0],r['aggregate'][phase]['control_tps']);close(arms[1],r['aggregate'][phase]['candidate_tps'])
    whole=100*(arms[1]/arms[0]-1);close(whole,r['aggregate'][phase]['delta_percent'])
    pairs={}
    for suffix in ['a','b']:
        arms=[rate([x for x in measured if x['case']==a+'-'+suffix],key,tokens) for a in ['control','candidate']]
        pairs[suffix]=100*(arms[1]/arms[0]-1)
        close(pairs[suffix],r['whole_curve_pair_delta_percent'][phase][suffix])
    deltas[phase]=(whole,pairs)
    for row in r['per_context']:
        xs=[x for x in measured if int(x['context'])==row['context']]
        arms=[rate([x for x in xs if x['candidate']==str(a)],key,tokens) for a in [False,True]]
        close(arms[0],row['control'][phase]);close(arms[1],row['candidate'][phase])
        close(100*(arms[1]/arms[0]-1),row[phase+'_delta_percent'])
    for row in strata['rows']:
        for suffix,order in [('a','AB'),('b','BA')]:
            a=next(x for x in measured if x['case']=='control-'+suffix and int(x['context'])==row['context'])
            b=next(x for x in measured if x['case']=='candidate-'+suffix and int(x['context'])==row['context'])
            old,new=int(a[key]),int(b[key]);delta=100*(Fraction(old,new)-1)
            assert row[order][phase+'_control_ns']==old and row[order][phase+'_candidate_ns']==new
            close(delta,row[order][phase+'_delta_percent'])
            assert row[order][phase+'_sign']==((delta>0)-(delta<0))
pp_supported=deltas['PP'][0]>0 and all(x>0 for x in deltas['PP'][1].values())
ar_consistent=deltas['AR'][0]<0 and all(x<0 for x in deltas['AR'][1].values())
eligible=pp_supported and not ar_consistent
assert r['decision']['retain_PP_candidate']==pp_supported
assert r['decision']['AR_negative_in_both_orders']==ar_consistent
assert r['decision']['eligible_for_normal_selection']==r['normal_selected_artifact_changed']==eligible
assert r['selected_normal_changed']==eligible and not r['selection_decision_pending']
assert not r['normal_default_changed_during_window']
assert r['decision']['selected']==('R654' if eligible else 'R648')
assert r['decision']['frozen_decision_protocol']==p['decision_protocol']
assert [x['actual_grid4_fixed_calls'] for x in review['profiles']]==[0,144]
for profile in review['profiles']:
    assert profile['HC_preparation_calls']==96 and profile['target_calls']==144
    count=sum(n for name,n in profile['prefill_counts'].items() if 'HcQ8NormViewPanelMix<' in name or '::HcMixDeferredPanelKernel(' in name)
    assert count==376 and profile['policy']['HC_preparation']['mirror_bytes']==629145600
assert review['profiles'][0]['decode_counts']==review['profiles'][1]['decode_counts']
assert review['profile_ledgers'][0]['closure_residual_ns']==0
assert read(H/'independent-exact-CPU-replay.json')['saved_artifact_hashes_reverified_after_replay']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'external-check.json')['passed']
assert read(R/'docs/development/validation/qwen-ssm-grid4-normal8k-r655-2026-10-31.json')==r
out=dict(passed=True,CPU_only=True,new_GPU_work=False,all24integer_samples_recomputed_with_Fraction=True,
    all4_AB_BA_strata_recomputed=True,warmups_preserved_and_excluded=True,
    predeclared_selection_rule_independently_verified=True,eligible_for_normal_selection=eligible,
    actual_automatic_SSM_HC_and_profiled_decode_guard_verified=True,exact_replay_and_closure_bound=True,
    selected=r['decision']['selected'],MTP_paused=True,future_grant=False,goal_complete=False,
    analysis_source_sha256={name:sha(H/name) for name in ['analyze-result.py','context-orders.py','publish-result.py','verify-publication.py']})
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
