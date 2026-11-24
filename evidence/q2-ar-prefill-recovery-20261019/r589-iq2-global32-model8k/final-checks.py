# SPDX-License-Identifier: MIT
"""Independently close frozen inputs, complete outputs, signed times and state."""
from pathlib import Path
import hashlib,json,math,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=sha(H/'window-plan.json');r=H/p['label']
assert want==(H/'window-plan.sha256').read_text().strip()
for section in ['source_sha256','analysis_source_sha256']:
    for path,digest in p[section].items():assert sha(R/path)==digest,path
for name,digest in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==digest,name
s=read(r/'strong-closure.json');release=read(r/'release.json');v=read(H/'verification.json')
assert s['commands']==[dict(case=name,index=i,actual_exit_code=0)for i,name in enumerate(p['cases'])]
assert s['independent_review_exit_code']==0 and s['passed']and release['passed']
assert s['plan_sha256']==release['plan_sha256']==want
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']
assert not release['future_grant']and release['lease_policy']=='owner-waived-five-fds'
for name,digest in s['artifact_hashes'].items():
    path=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else r/name
    assert sha(path)==digest,name
assert len(s['artifact_hashes'])==148
assert read(H/'external-check.json')['passed']
assert len(read(H/'external-check.json')['scans'])==2
replay=read(H/'independent-exact-CPU-replay.json')
assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert read(H/'replay-thermal/result.json')['exit_code']==0
assert read(H/'publication-thermal/result.json')['exit_code']==0
data=read(r/'independent-review.json');receipt=read(H/'result.json');decision=read(H/'decision.json')
assert receipt==read(R/'docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json')
measured=[run for run in data['runs']if run['performance_assessed']]
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    times={arm:sum(x[key]for run in measured if run['candidate']is arm for x in run['points'])for arm in [False,True]}
    values={arm:8*tokens*1e9/times[arm]for arm in [False,True]}
    assert math.isclose(values[False],receipt['aggregate'][phase]['control_tps'],rel_tol=1e-14)
    assert math.isclose(values[True],receipt['aggregate'][phase]['candidate_tps'],rel_tol=1e-14)
    assert math.isclose((values[True]/values[False]-1)*100,receipt['aggregate'][phase]['delta_percent'],rel_tol=1e-12)
assert all(v>0 for v in receipt['whole_curve_pair_delta_percent']['PP'].values())
assert len(data['points'])==4 and data['points'][-1]['PP_delta_percent']<0
assert decision['accepted_for_normal_prefill_delivery']and not decision['automatic_normal_delivery_accepted']
assert not decision['normal_selected_artifact_changed']and decision['no_minimum_gain_cutoff']and decision['no_post_hoc_context_fit']
assert data['profile_ledgers'][0]['closure_residual_ns']==0
assert receipt['profile_span_delta_ns']>0 and receipt['profile_operator_delta_ns']>0
assert not receipt['causal_resource_explanation_established']and receipt['profile_timing_is_not_throughput']
assert not receipt['quality_assessed']and not receipt['all_cell_PP_noninferiority_proven']
assert[prof['actual_global32_calls']for prof in data['profiles']]==[0,192]
assert all(prof['actual_native_tail_calls']==384 and prof['actual_late_fallback_calls']==192 for prof in data['profiles'])
current=read(E/'CURRENT.json')
assert current['active_runtime']is None and current['active_gpu_window']is None and not current['owned_gpu_work_remaining']
for key in ['latest_release','latest_actual_release','latest_remote_window']:
    assert current[key]['label']==p['label']and current[key]['release_sha256']==v['release_sha256']
assert sha(R/current['r589']['receipt'])==current['r589']['sha256']
assert current['selected_normal_build']['build_root']=='build/q2-ssm-q8-buffer-normal-r584'
for pin in current['selected_normal_build']['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
assert not current['goal_complete']
provenance=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['GPU_model_qualification']
assert sha(R/provenance['receipt'])==provenance['sha256']and not provenance['model_selected']
subprocess.run(['git','diff','--check'],cwd=R,check=True)
out=dict(passed=True,plan_sha256=want,all148_artifact_hashes_reverified=True,
    frozen_methods_unchanged=True,exact_independent_CPU_replay=True,full_measured_and_warm_outputs_preserved=True,
    signed_profile_counterevidence_preserved=True,small_positive_accepted_for_normal_delivery=True,
    no_default_change=True,no_new_GPU_work=True,all_current_release_aliases_match=True,
    MTP_paused=True,broader_goal_complete=False,future_grant=False)
(H/'final-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
