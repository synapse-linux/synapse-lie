# SPDX-License-Identifier: MIT
"""Retain every unprofiled sample and signed diagnostic interval; no default decision or inherited AR conclusion."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json')
assert p['label']=='lie-ssm-lds-colour-model256k-20261030-r623'
assert sha(H/'window-plan.json')=='be20deecbcd0e4e1045fcb34fb16d8e6b25745599dfd75e9bf92e72bb280ac4e'
assert v['passed']and v['external_passed']and v['actual_launch_exit']==0
assert p['same_GPU_fatbin_both']and p['control_hip_fatbin_sha256']==p['hip_fatbin_sha256']
s=read(r/'strong-closure.json');release=read(r/'release.json')
assert s['passed']and release['passed']and s['independent_review_exit_code']==0
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']
replay=read(H/'independent-exact-CPU-replay.json')
assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
d=read(r/'independent-review.json');assert d['passed']and d['excluded_samples']==0
assert d['actual_lds_colour_launches_verified']and[d['profiles'][i]['actual_lds_colour_calls']for i in [0,1]]==[0,4608]
assert all(x['target_calls']==4608 for x in d['profiles'])
assert d['profiles'][0]['decode_counts']==d['profiles'][1]['decode_counts']
assert d['profile_ledgers'][0]['closure_residual_ns']==0
runs=[x for x in d['runs']if x['performance_assessed']]
assert[x['case']for x in runs]==['control-a','candidate-a','candidate-b','control-b']
assert len(d['runs'])==6 and all([point['context']for point in run['points']]==list(range(2048,262145,2048)) for run in d['runs'])
def rate(runs,key,tokens):
 points=[point for run in runs for point in run['points']]
 return len(points)*tokens*1e9/sum(x[key]for x in points)
whole={};pairs={};rates={}
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
 a,b=[rate([x for x in runs if x['candidate']is arm],key,tokens)for arm in [False,True]]
 whole[phase]=dict(control_tps=a,candidate_tps=b,delta_percent=100*(b/a-1))
 pairs[phase]={}
 for suffix in ['a','b']:
  a,b=[sum(point[key]for point in next(x for x in runs if x['case']==arm+'-'+suffix)['points'])for arm in ['control','candidate']]
  pairs[phase][suffix]=100*(a/b-1)
for run in runs:rates[run['case']]=dict(PP=rate([run],'prefill_ns',2048),AR=rate([run],'decode_ns',128))
fields=['case','candidate','performance_assessed','predeclared_process_warmup','context','prefill_ns','decode_ns','pp_tps','tg_tps','total_ns','checkpoint_capture_ns','checkpoint_restore_ns','snapshot_payload_bytes']
with(H/'samples.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
 for run in d['runs']:
  for point in run['points']:
   row={k:run[k]for k in fields[:4]};row.update({k:point[k]for k in fields[4:]});w.writerow(row)
assert len(list(csv.DictReader((H/'samples.csv').open())))==768
profile=dict(performance_assessed=False,complete_signed_ledgers=d['profile_ledgers'],
 complete_profile_operator_times_ns={x['case']:x['target_ns']for x in d['profiles']},
 all_prefill_interval_totals={x['case']:x['prefill']for x in d['profiles']},
 per_chunk_operator_delta_ns=[dict(frontier=a['frontier'],control_ns=a['target_ns'],candidate_ns=b['target_ns'],delta_ns=b['target_ns']-a['target_ns'])for a,b in zip(d['profiles'][0]['chunks'],d['profiles'][1]['chunks'],strict=True)],
 causal_resource_explanation_established=False,profile_timing_is_not_throughput=True)
(H/'profile-attribution.json').write_text(json.dumps(profile,indent=2)+'\n')
peak={}
for file in r.glob('*.observations.json'):
 for row in read(file):
  for name,value in row['sensors'].items():
   if name.startswith(('k10temp/temp','amdgpu/temp'))and name.endswith('_input'):
    device=name.split('/')[0];peak[device]=max(peak.get(device,-999999),value)
assert peak['k10temp']<=100000
out=dict(passed=True,plan_sha256=sha(H/'window-plan.json'),private_shared_model_functional_gate_passed=True,composition_matched_model_gate_passed=True,
 aggregate=whole,whole_curve_pair_delta_percent=pairs,per_context=d['points'],run_rates=rates,
 all_candidate_whole_curve_PP_samples_above_all_controls=min(x['PP']for n,x in rates.items()if n.startswith('candidate'))>max(x['PP']for n,x in rates.items()if n.startswith('control')),
 all_cell_PP_noninferiority_proven=False,all_samples_preserved=True,excluded_samples=0,
 no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,ordinary_AR_dispatch_changed=False,
 profile_operator_delta_ns=d['profiles'][1]['target_ns']-d['profiles'][0]['target_ns'],
 profile_span_delta_ns=d['profile_ledgers'][0]['interval_deltas_ns']['span_ns'],
 profile_kernel_delta_ns=d['profile_ledgers'][0]['interval_deltas_ns']['kernel_ns'],
 profile_timing_is_not_throughput=True,causal_resource_explanation_established=False,
 CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,
 selected_normal_changed=False,selection_decision_pending=True,quality_assessed=False,future_grant=False)
(H/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,aggregate=whole,pair_changes=pairs,full_context_points=len(d['points']),all_samples_preserved=True)),flush=True)
