# SPDX-License-Identifier: MIT
"""Price every normal-delivery sample and diagnostic interval after exact replay."""
import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
assert v['passed'] and v['external_passed'] and v['actual_launch_exit']==0
assert p['same_binary'] is False and p['same_executable_path'] is False
assert p['control_binary_sha256']!=p['candidate_binary_sha256']
strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
replay=read(H/'independent-exact-CPU-replay.json')
assert replay['passed'] and replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
d=read(root/'independent-review.json')
assert d['passed'] and d['excluded_samples']==0 and d['actual_original_model_frontiers']==26
assert d['actual_lds_layout_ssm_launches_verified'] and d['loaded_selected_whole_images_verified']
assert d['unchanged_other_dispatch_geometry_verified']
for candidate,profile in zip((False,True),d['profiles'],strict=True):
    assert profile['candidate'] is candidate and profile['target_calls']==288
    assert len(profile['chunks'])==4
    for chunk in profile['chunks']:
        assert chunk['projection_calls']==chunk['boundary_calls']==36
        assert chunk['buffer_calls']==(36 if candidate else 0)
assert d['profiles'][0]['decode_counts']==d['profiles'][1]['decode_counts']
assert d['profile_ledgers'][0]['closure_residual_ns']==0
runs=[r for r in d['runs'] if r['performance_assessed']]
assert [r['case'] for r in runs]==['control-a','candidate-a','candidate-b','control-b']
def rate(runs,key,tokens):
    points=[point for run in runs for point in run['points']]
    return len(points)*tokens*1e9/sum(point[key] for point in points)
aggregate={};pairs={};run_rates={}
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    a,b=[rate([r for r in runs if r['candidate'] is arm],key,tokens) for arm in (False,True)]
    aggregate[phase]=dict(control_tps=a,candidate_tps=b,delta_percent=(b/a-1)*100)
    pairs[phase]={}
    for suffix in ('a','b'):
        a,b=[sum(point[key] for point in next(r for r in runs if r['case']==arm+'-'+suffix)['points']) for arm in ('control','candidate')]
        pairs[phase][suffix]=(a/b-1)*100
for run in runs:
    run_rates[run['case']]=dict(PP=rate([run],'prefill_ns',2048),AR=rate([run],'decode_ns',128))
fields=['case','candidate','performance_assessed','predeclared_process_warmup','context','prefill_ns','decode_ns','pp_tps','tg_tps','total_ns','checkpoint_capture_ns','checkpoint_restore_ns','snapshot_payload_bytes']
with (H/'samples.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
    for run in d['runs']:
        for point in run['points']:
            row={k:run[k] for k in fields[:4]};row.update({k:point[k] for k in fields[4:]});writer.writerow(row)
assert len(list(csv.DictReader((H/'samples.csv').open())))==24
profile=dict(performance_assessed=False,complete_signed_ledgers=d['profile_ledgers'],
    complete_profile_operator_times_ns={x['case']:x['target_ns'] for x in d['profiles']},
    all_prefill_interval_totals={x['case']:x['prefill'] for x in d['profiles']},
    per_chunk_operator_delta_ns=[dict(frontier=a['frontier'],control_ns=a['target_ns'],candidate_ns=b['target_ns'],delta_ns=b['target_ns']-a['target_ns']) for a,b in zip(d['profiles'][0]['chunks'],d['profiles'][1]['chunks'],strict=True)],
    causal_resource_explanation_established=False,profile_timing_is_not_throughput=True)
(H/'profile-attribution.json').write_text(json.dumps(profile,indent=2)+'\n')
peak={}
for file in root.glob('*.observations.json'):
    for row in read(file):
        for name,value in row['sensors'].items():
            if name.startswith(('k10temp/temp','amdgpu/temp')) and name.endswith('_input'):
                device=name.split('/')[0];peak[device]=max(peak.get(device,-999999),value)
assert peak['k10temp']<=100000
result=dict(passed=True,plan_sha256=sha(H/'window-plan.json'),normal_runtime_functional_gate_passed=True,
    aggregate=aggregate,whole_curve_pair_delta_percent=pairs,per_context=d['points'],run_rates=run_rates,
    all_samples_preserved=True,excluded_samples=0,no_minimum_gain_cutoff=True,no_posthoc_context_fit=True,
    ordinary_AR_dispatch_changed=False,AR_delta_is_noncausal_guard=True,
    profile_operator_delta_ns=d['profiles'][1]['target_ns']-d['profiles'][0]['target_ns'],
    profile_kernel_delta_ns=d['profile_ledgers'][0]['interval_deltas_ns']['kernel_ns'],
    profile_span_delta_ns=d['profile_ledgers'][0]['interval_deltas_ns']['span_ns'],
    profile_timing_is_not_throughput=True,causal_resource_explanation_established=False,
    CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,
    selection_decision_pending=True,selected_normal_changed=False,quality_assessed=False,future_grant=False)
(H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,aggregate=aggregate,pairs=pairs,points=d['points'])),flush=True)
