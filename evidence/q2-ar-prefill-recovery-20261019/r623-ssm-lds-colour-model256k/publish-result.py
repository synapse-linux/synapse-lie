# SPDX-License-Identifier: MIT
"""Publish all closed 256K samples without predicting the direction of changes."""
import csv,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label']
v=read(H/'verification.json');a=read(H/'analysis.json');d=read(root/'independent-review.json')
s=read(root/'strong-closure.json');release=read(root/'release.json')
external=read(H/'external-check.json');replay=read(H/'independent-exact-CPU-replay.json')
assert all(x['passed']for x in (v,a,d,s,release,external,replay))
assert s['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(p['cases'])]
assert s['independent_review_exit_code']==0 and len(s['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']==148
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'replay-thermal/result.json')['exit_code']==0 and read(H/'result-analysis-thermal/result.json')['exit_code']==0
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert not release['future_grant']and release['lease_policy']=='owner-waived-five-fds'
assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
for group in ('source_sha256','analysis_source_sha256'):
 for n,w in p[group].items():assert sha(R/n)==w,n
assert len(a['per_context'])==128 and all(len(x['points'])==128 for x in d['runs'])and len(d['runs'])==6
assert d['actual_lds_colour_launches_verified']and[x['actual_lds_colour_calls']for x in d['profiles']]==[0,4608]
assert all(x['target_calls']==4608 for x in d['profiles'])and d['profiles'][0]['decode_counts']==d['profiles'][1]['decode_counts']
assert d['profile_ledgers'][0]['closure_residual_ns']==0
counts=dict(PP_positive_context_means=sum(x['PP_delta_percent']>0 for x in a['per_context']),
 PP_positive_both_pairs=sum(x['PP_positive_pairs']==2 for x in a['per_context']),
 AR_negative_context_means=sum(x['AR_delta_percent']<0 for x in a['per_context']))
positive=a['aggregate']['PP']['delta_percent']>0
pairs=a['whole_curve_pair_delta_percent']
reason=(f"Matched aggregate PP {a['aggregate']['PP']['delta_percent']:+.7f}% and AR {a['aggregate']['AR']['delta_percent']:+.7f}%; "
 f"PP order pairs {pairs['PP']['a']:+.7f}/{pairs['PP']['b']:+.7f}%, AR order pairs {pairs['AR']['a']:+.7f}/{pairs['AR']['b']:+.7f}%. "
 f"{counts['PP_positive_context_means']}/128 PP means are positive; {counts['PP_positive_both_pairs']}/128 are positive in both pairs. "
 "Retain every positive cell and all counterevidence; no minimum-gain threshold or post-hoc context cutoff. This private comparison does not automatically promote a rebuilt normal default.")
next_step='Assess normal/qualified-phase delivery from this complete curve, both order strata and the unchanged AR guard; retain every small positive with no gain floor. R626 complete HC-down buffer qualification is locally ready and may be frozen only after this verified release and fresh live checks. R584 remains selected and MTP paused until a verified delivery decision; no unchanged long benchmark retry is admitted here.'
decision=dict(reason=reason,small_positive_retained=positive,all_positive_cells_retained=True,arbitrary_gain_floor=None,
 no_posthoc_context_cutoff=True,normal_default_promoted=False,unchanged_retry_planned=False,
 selected='R584',causal_resource_explanation_established=False,task_quality_assessed=False,next=next_step)
result=dict(schema='lie.qwen.ssm-lds-colour-model256k.v1',passed=True,label=p['label'],plan_sha256=sha(H/'window-plan.json'),
 actual_GPU_test=True,actual_model_launch_verified=True,all770_frontiers_verified=True,unprofiled_frontiers=768,
 measured_frontiers=512,warmup_frontiers=256,context_points=128,target_calls_per_profile=4608,
 actual_candidate_calls=[x['actual_lds_colour_calls']for x in d['profiles']],
 same_binary_and_path_OFF_ON=True,binary_sha256=p['control_binary_sha256'],numerical_kernel_recompiled=False,
 original_Q8_F16_and_F32_coefficient_values_preserved=True,new_precision_narrowing=False,
 ordinary_AR_dispatch_changed=False,AR_delta_is_noncausal_guard=True,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=pairs,context_sign_counts=counts,decision=decision,
 selected='R584',normal_default_changed=False,MTP_optimization_paused=True,
 original_model_physical_IDs_and_full_reference_output_IDs_verified=True,quality_assessed=False,
 artifact_hashes_verified=148,exact_saved_CPU_replay=True,external_two_scans_pass=True,
 external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
 source_commit=p['source_commit'],source_sha256=p['source_sha256'],actual_commands=s['commands'],
 preflight_actual_exits=read(root/'admission.json')['preflight_exits'],admission=read(root/'admission.json'),
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
 CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'],CPU_limit_C=100,
 leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
 method_negative_controls=206,invalid_fresh_states_rejected=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
 actual_driver=read(H/'actual-window-driver-result.json'),future_grant=False,owned_GPU_work_remaining=False,goal_complete=False,
 analysis_sha256=sha(H/'analysis.json'),profile_attribution_sha256=sha(H/'profile-attribution.json'))
put(H/'decision.json',decision);put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json';put(receipt,result)
shutil.copyfile(H/'samples.csv',D/'SSM-LDS-COLOUR-MODEL256K-R623-SAMPLES.csv')
shutil.copyfile(H/'profile-attribution.json',D/'SSM-LDS-COLOUR-MODEL256K-R623-PROFILE.json')
with(D/'SSM-LDS-COLOUR-MODEL256K-R623.csv').open('w',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['context','control_PP_tps','candidate_PP_tps','PP_delta_percent','PP_positive_pairs','control_AR_tps','candidate_AR_tps','AR_delta_percent','AR_positive_pairs'])
 for x in a['per_context']:w.writerow([x['context'],x['control']['PP'],x['candidate']['PP'],x['PP_delta_percent'],x['PP_positive_pairs'],x['control']['AR'],x['candidate']['AR'],x['AR_delta_percent'],x['AR_positive_pairs']])
lines=['<!-- SPDX-License-Identifier: MIT -->','# SSM LDS layout: actual original-model full256K comparison R623','',
 'All8 commands, frozen review, exact saved CPU replay and two external scans pass;148 hashes verify. Both diagnostic profiles reach4608 target calls, candidate only in its arm. All physical input prefixes, every128-token output and every256K frontier verify. This is not a Terminal Bench quality gate.','',
 'Identical R622 captured executable/path and GPU module OFF/ON, C1 AR/noMTP corpus-walk-core, PP2048/chunk2048/TG128, context2K..256K in2048 increments, capacity262273/Yarn2, RAM/live/SSD reuse off. No numerical kernel rebuild. Both profiles use TG1 and are excluded from throughput; both full process-warmup walks remain in the sample table.','',
 '| Phase | Control tok/s | Candidate tok/s | Aggregate change | Pair a | Pair b |','|---|---:|---:|---:|---:|---:|']
for phase in ('PP','AR'):
 z=a['aggregate'][phase];q=pairs[phase]
 lines.append(f"| {phase} | {z['control_tps']:.6f} | {z['candidate_tps']:.6f} | {z['delta_percent']:+.7f}% | {q['a']:+.7f}% | {q['b']:+.7f}% |")
lines+=['',reason,'',
 'Ordinary AR GPU dispatch is unchanged. Its observed rate delta is a phase guard, not an isolated decode-kernel gain.','',
 '## All128 measured context frontiers','',
 'PP measures the next physical2048-token chunk at each frontier; AR measures the corresponding TG128 window. Each mean combines both declared matched walks by time.','',
 '| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |','|---:|---:|---:|---:|---:|---:|---:|']
for x in a['per_context']:
 lines.append(f"| {x['context']} | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.5f}% | {x['control']['AR']:.5f} | {x['candidate']['AR']:.5f} | {x['AR_delta_percent']:+.5f}% |")
lines+=['','[All exact cells and pair signs](SSM-LDS-COLOUR-MODEL256K-R623.csv). [All768 warmup/measured samples](SSM-LDS-COLOUR-MODEL256K-R623-SAMPLES.csv).','',
 f"The diagnostic signed interval ledger closes with zero residual: target delta {a['profile_operator_delta_ns']/1e6:+.6f}ms, whole kernel delta {a['profile_kernel_delta_ns']/1e6:+.6f}ms, span delta {a['profile_span_delta_ns']/1e6:+.6f}ms. Profiles do not measure model throughput or establish DRAM/occupancy/resource causes. [Complete signed profile ledger](SSM-LDS-COLOUR-MODEL256K-R623-PROFILE.json).",'',
 f"CPU/GPU peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f} C; CPU limit100 C. Actual driver {result['actual_driver']['elapsed_s']:.3f}s. Strong SHA256 `{v['strong_sha256']}`; release SHA256 `{v['release_sha256']}`. Both external scans precede exact CPU replay. Leases/ports are owner-waived and empty; no waived check is claimed. No own GPU workload or future grant remains.",'',next_step,'',
 '[Receipt](../../../../../development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json).','']
(D/'SSM-LDS-COLOUR-MODEL256K-R623.md').write_text('\n'.join(lines))
state=H.parent/'CURRENT.json';c=read(state)
assert c['active_gpu_window']['plan_sha256']==result['plan_sha256']
latest=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=148,future_grant=False)
for key in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):c[key]=latest
c['active_gpu_window']=c['active_runtime']=None;c['owned_gpu_work_remaining']=False
c['goal_complete']=c['goal_achieved']=False
c['r623']=dict(receipt=str(receipt.relative_to(R)),status='ACTUAL_GPU_LONG_COMPARISON_CLOSED',aggregate=a['aggregate'],decision=decision)
c['latest_completed_block']='R623 full256K model comparison complete;148 hashes,exact CPU replay,two external scans;all128 contexts and all768 samples published'
for key in ('next','next_action','next_available_safe_action','current_work'):c[key]=next_step
put(state,c)
print(json.dumps(dict(passed=True,contexts=128,hashes=148,aggregate=a['aggregate'],selected='R584',scope_closed=True)))
