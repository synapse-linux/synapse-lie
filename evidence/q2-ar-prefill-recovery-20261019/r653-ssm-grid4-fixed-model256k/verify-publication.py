# SPDX-License-Identifier: MIT
"""Recompute the published rates directly from every saved integer sample."""
from fractions import Fraction
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),(a,b)
p=read(H/'window-plan.json');root=H/p['label'];r=read(H/'result.json');v=read(H/'verification.json')
rate_checks=read(H/'postprocessing-rate-checks.json')
assert rate_checks['passed'] and rate_checks['CPU_only'] and not rate_checks['actual_R653_qualification']
assert rate_checks['points']==128 and rate_checks['raw_warmup_and_measured_samples']==768
assert rate_checks['warmup_timings_cannot_change_means'] and rate_checks['no_historical_timings_reused_as_R653_results']
assert rate_checks['all128_AB_BA_PP_AR_strata_checked'] and rate_checks['all9_order_sign_pairs_checked']
for name,want in rate_checks['source_sha256'].items():assert sha(H/name)==want,name
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
assert r['passed'] and r['actual_original_model_test'] and v['passed']
assert r['base_preparation_receipt']==p['base_preparation_receipt']
assert r['build_receipt_sha256']==p['build_receipt_sha256']==sha(R/p['base_preparation_receipt'])
assert sha(root/'strong-closure.json')==r['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==r['release_sha256']
assert s['independent_review_exit_code']==0 and len(s['commands'])==8
assert all(x['actual_exit_code']==0 for x in s['commands'])
interim_proofs={}
for filename,field,expected in [
    ('profile-gates.json','diagnostics',p['cases'][:2]),
    ('warmup-gates-latest.json','terminal_warmups',p['cases'][2:4]),
]:
    gate=read(H/filename)
    assert gate['passed'] and gate['plan_sha256']==sha(H/'window-plan.json')
    assert [x['case'] for x in gate[field]]==expected
    for row in gate[field]:
        index=p['cases'].index(row['case'])
        name=str(index)+'-'+row['case']+'-case-review.json'
        assert row['actual_exit_code']==0
        assert row['case_review_sha256']==sha(root/name)==s['artifact_hashes'][name]
        if field=='terminal_warmups':
            outputs=[x['native_output_ids'] for x in read(root/name)['points']]
            assert len(outputs)==row['full_output_streams_verified']==128
            assert all(len(x)==128 for x in outputs)
            assert hashlib.sha256(json.dumps(outputs,separators=(',',':')).encode()).hexdigest()==row['output_streams_sha256']
    interim_proofs[filename]=sha(H/filename)
assert r['normal_HC_panel_preserved_both'] and not r['normal_default_changed'] and r['MTP_paused']
assert r['decision']['selected']=='R648' and r['decision']['arbitrary_gain_floor'] is None
assert not r['decision']['posthoc_context_cutoff']
rows=list(csv.DictReader((H/'samples.csv').open()));assert len(rows)==768
assert (H/'samples.csv').read_bytes()==(D/'SSM-GRID4-FIXED-MODEL256K-R653-SAMPLES.csv').read_bytes()
measured=[x for x in rows if x['performance_assessed']=='True'];assert len(measured)==512
assert {x['context'] for x in measured}=={str(n) for n in range(2048,262145,2048)}
strata=read(H/'context-orders.json');assert strata['passed']
assert strata['rows']==r['context_orders'] and len(strata['rows'])==128
assert strata['source_review_sha256']==sha(root/'independent-review.json')
assert (H/'context-orders.csv').read_bytes()==(D/'SSM-GRID4-FIXED-MODEL256K-R653-ORDERS.csv').read_bytes()
serialized_orders=list(csv.DictReader((H/'context-orders.csv').open()))
assert len(serialized_orders)==128
for encoded,decoded in zip(serialized_orders,strata['rows'],strict=True):
    assert int(encoded['context'])==decoded['context']
    expected_fields={'context'}|{order+'_'+key for order in ['AB','BA'] for key in decoded[order]}
    assert set(encoded)==expected_fields
    for order in ['AB','BA']:
        for key,value in decoded[order].items():
            if key.endswith('_delta_percent'):close(float(encoded[order+'_'+key]),value)
            else:assert int(encoded[order+'_'+key])==value
independent_counts={phase:dict(both_positive=0,both_negative=0,opposed=0,includes_tie=0) for phase in ['PP','AR']}
for row in strata['rows']:
    for suffix,order in [('a','AB'),('b','BA')]:
        old=next(x for x in measured if x['case']=='control-'+suffix and int(x['context'])==row['context'])
        new=next(x for x in measured if x['case']=='candidate-'+suffix and int(x['context'])==row['context'])
        for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
            a,b=int(old[key]),int(new[key]);value=row[order]
            assert value[phase+'_control_ns']==a and value[phase+'_candidate_ns']==b
            delta=100*(Fraction(tokens*10**9,b)/Fraction(tokens*10**9,a)-1)
            close(float(delta),value[phase+'_delta_percent'])
            assert value[phase+'_sign']==((delta>0)-(delta<0))
    for phase in ['PP','AR']:
        signs=[]
        for order in ['AB','BA']:
            value=row[order];a,b=value[phase+'_control_ns'],value[phase+'_candidate_ns']
            signs.append((a>b)-(a<b))
        if signs==[1,1]:key='both_positive'
        elif signs==[-1,-1]:key='both_negative'
        elif signs[0]*signs[1]<0:key='opposed'
        else:key='includes_tie'
        independent_counts[phase][key]+=1
for phase in ['PP','AR']:
    assert sum(independent_counts[phase].values())==128
    assert independent_counts[phase]==strata[phase+'_sign_counts']==r[phase+'_context_order_sign_counts']
def rate(xs,key,tokens):return Fraction(len(xs)*tokens*10**9,sum(int(x[key]) for x in xs))
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    arms=[rate([x for x in measured if x['candidate']==str(a)],key,tokens) for a in [False,True]]
    close(float(arms[0]),r['aggregate'][phase]['control_tps']);close(float(arms[1]),r['aggregate'][phase]['candidate_tps'])
    close(float(100*(arms[1]/arms[0]-1)),r['aggregate'][phase]['delta_percent'])
    for suffix in ['a','b']:
        arms=[rate([x for x in measured if x['case']==a+'-'+suffix],key,tokens) for a in ['control','candidate']]
        close(float(100*(arms[1]/arms[0]-1)),r['whole_curve_pair_delta_percent'][phase][suffix])
    for row in r['per_context']:
        xs=[x for x in measured if int(x['context'])==row['context']]
        arms=[rate([x for x in xs if x['candidate']==str(a)],key,tokens) for a in [False,True]]
        close(float(arms[0]),row['control'][phase]);close(float(arms[1]),row['candidate'][phase])
assert [x['actual_grid4_fixed_calls'] for x in review['profiles']]==[0,4608]
for profile in review['profiles']:
    assert profile['HC_preparation_calls']==96 and profile['target_calls']==4608
    counts=profile['prefill_counts']
    hc=sum(n for name,n in counts.items() if 'HcQ8NormViewPanelMix<' in name or '::HcMixDeferredPanelKernel(' in name)
    # The selected HC kernels are independently pinned by the current source plan.
    expected=sum(n for name,n in p['expected_control_2k_counts'].items() if 'HcQ8NormViewPanelMix<' in name or '::HcMixDeferredPanelKernel(' in name)
    assert hc==128*expected==12032,(hc,expected)
    assert profile['policy']['HC_preparation']['mirror_bytes']==629145600
assert review['profiles'][0]['decode_counts']==review['profiles'][1]['decode_counts']
assert review['profile_ledgers'][0]['closure_residual_ns']==0
assert read(H/'independent-exact-CPU-replay.json')['saved_artifact_hashes_reverified_after_replay']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'external-check.json')['passed']
assert read(R/'docs/development/validation/qwen-ssm-grid4-fixed-model256k-r653-2026-10-31.json')==r
out=dict(passed=True,CPU_only=True,new_GPU_work=False,all768integer_samples_recomputed_with_Fraction=True,
    warmups_preserved_and_excluded_from_means=True,aggregate_contexts_and_both_orders_verified=True,
    actual_SSM_HC_selection_and_unchanged_decode_verified=True,exact_review_replay_and_closure_bound=True,
    interim_profile_and_warmup_proofs_crosschecked_against_final_inventory=True,
    interim_proof_sha256=interim_proofs,
    full_range_arithmetic_replay_sha256=sha(H/'postprocessing-rate-checks.json'),
    all128_AB_BA_integer_strata_independently_verified=True,
    published_order_CSV_and_sign_counts_independently_verified=True,
    analysis_source_sha256={name:sha(H/name) for name in ['analyze-result.py','context-orders.py','publish-result.py','verify-publication.py','test-postprocessing-rates.py']},
    normal_R648_unchanged=True,MTP_paused=True,future_grant=False,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
