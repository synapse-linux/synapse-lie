# SPDX-License-Identifier: MIT
"""Independently rederive rates from saved integer durations and check publication."""
import csv,hashlib,json,math
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];review=read(root/'independent-review.json')
v=read(H/'verification.json');result=read(H/'result.json');analysis=read(H/'analysis.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()==result['plan_sha256']
for key in ['passed','all_samples_preserved','actual_model_test','exact_CPU_replay','external_retirement_passed']:assert result[key]is True
assert result['excluded_samples']==0 and result['normal_promotion']is False
assert result['selected_normal_changed']is False and result['full_context_tested']is False
assert not result['owned_GPU_work_remaining']and not result['future_grant']
assert result['per_context']==analysis['per_context']==review['points']
assert read(R/'docs/development/validation/qwen-iq2-header-reuse-model8k-r677-2026-10-31.json')==result
runs=[x for x in review['runs']if x['performance_assessed']]
assert[x['case']for x in runs]==['control-a','candidate-a','candidate-b','control-b']
def exact_rate(rows,key,tokens):return Fraction(len(rows)*tokens*10**9,sum(x[key]for x in rows))
def check(want,got):assert math.isclose(float(want),got,rel_tol=1e-12,abs_tol=1e-10),(float(want),got)
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    arms={arm:[point for run in runs if run['candidate']is arm for point in run['points']]for arm in [False,True]}
    rates={arm:exact_rate(rows,key,tokens)for arm,rows in arms.items()}
    for arm,label in [(False,'control_tps'),(True,'candidate_tps')]:check(rates[arm],result['aggregate'][phase][label])
    check(100*(rates[True]/rates[False]-1),result['aggregate'][phase]['delta_percent'])
    for suffix in ['a','b']:
        times={arm:sum(x[key]for x in next(run for run in runs if run['case']==arm+'-'+suffix)['points'])for arm in ['control','candidate']}
        check(100*(Fraction(times['control'],times['candidate'])-1),result['order_pair_delta_percent'][phase][suffix])
    for index,row in enumerate(result['per_context']):
        rates={arm:exact_rate([run['points'][index]for run in runs if run['candidate']is arm],key,tokens)for arm in [False,True]}
        for arm,label in [(False,'control'),(True,'candidate')]:check(rates[arm],row[label][phase])
        check(100*(rates[True]/rates[False]-1),row[phase+'_delta_percent'])
retained=result['aggregate']['PP']['delta_percent']>0 and all(x>0 for x in result['order_pair_delta_percent']['PP'].values())
assert result['retain_for_full_context']is retained
assert result['normal_promotion_blocked_by_AR_guard']is all(x<0 for x in result['order_pair_delta_percent']['AR'].values())
strong=read(root/'strong-closure.json');release=read(root/'release.json');external=read(H/'external-check.json')
assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==result['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==result['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and external['passed']
assert all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
for name,want in strong['artifact_hashes'].items():
    file=R/p['local_inputs'][name]if name=='qwen-bench'else root/name
    assert sha(file)==want,name
for path,want in p['source_sha256'].items():assert sha(R/path)==want,path
for path,want in p['analysis_source_sha256'].items():assert sha(R/path)==want,path
assert sha(H/'samples.csv')==sha(D/'IQ2-HEADER-REUSE-MODEL8K-R677-SAMPLES.csv')
assert sha(H/'context-orders.csv')==sha(D/'IQ2-HEADER-REUSE-MODEL8K-R677-ORDERS.csv')
assert len(list(csv.DictReader((H/'samples.csv').open())))==24
before=read(H/'campaign-state-before-R677.json');current=read(E/'CURRENT.json')
for key in ['selected_build','selected_normal_build','selected_artifacts','latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope']:
    assert current.get(key)==before.get(key),key
out=dict(passed=True,all_raw_artifacts_rehashed=True,artifact_hashes_verified=len(strong['artifact_hashes']),
    integer_duration_rates_rederived=True,all24_samples_and4_contexts_preserved=True,
    frozen_preprocessing_and_current_source_unchanged=True,normal_selection_and_canonical_rates_unchanged=True,
    postprocessing_added_after_freeze=True,GPU_used=False,new_model_work=False,
    source_sha256={n:sha(H/n)for n in ['analyze-result.py','context-orders.py','publish-result.py','verify-result.py','observe.py']})
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
