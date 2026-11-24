# SPDX-License-Identifier: MIT
"""Publish every full-context sample and preserve the observed AR guard."""
import base64,csv,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(H/'window-plan.json');v=read(H/'verification.json');a=read(H/'analysis.json');replay=read(H/'independent-exact-CPU-replay.json')
root=H/p['label'];d=read(root/'independent-review.json');release=read(root/'release.json');strong=read(root/'strong-closure.json');external=read(H/'external-check.json')
assert all(x['passed']for x in [v,a,replay,d,release,strong,external])
assert v['artifact_hashes_verified']==replay['artifact_hashes_verified']==148
assert v['strong_sha256']==sha(root/'strong-closure.json')==release['strong_closure_sha256']
assert v['release_sha256']==sha(root/'release.json')==external['release_sha256']
assert len(external['scans'])==2 and all(not row['kfd']and not row['owned_pids']and not any(row['groups'].values())for row in external['scans'])
assert not release['future_grant']and release['lease_policy']=='owner-waived-five-fds'
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert read(H/'replay-thermal/result.json')['exit_code']==0
assert read(H/'result-analysis-thermal/result.json')['exit_code']==0
assert len(a['per_context'])==128 and all(len(r['points'])==128 for r in d['runs'])
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
shutil.copy2(H/'samples.csv',D/'OUTPUT-Q8-ADDRESS-MODEL256K-R601-SAMPLES.csv')
with(D/'OUTPUT-Q8-ADDRESS-MODEL256K-R601.csv').open('w',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['context','control_PP_tps','candidate_PP_tps','PP_delta_percent','PP_positive_pairs','control_AR_tps','candidate_AR_tps','AR_delta_percent','AR_positive_pairs'])
 for row in a['per_context']:w.writerow([row['context'],row['control']['PP'],row['candidate']['PP'],row['PP_delta_percent'],row['PP_positive_pairs'],row['control']['AR'],row['candidate']['AR'],row['AR_delta_percent'],row['AR_positive_pairs']])
receipt=dict(schema='lie.qwen.output-q8-address-model256k.v1',passed=True,run=p['label'],plan_sha256=sha(H/'window-plan.json'),
 actual_commands=strong['commands'],all_770_frontiers_verified=True,unprofiled_frontiers=768,context_points=128,
 target_calls_per_profile=4608,actual_buffer_calls=[z['actual_buffer32_calls']for z in d['profiles']],
 same_binary_and_path_OFF_ON=True,binary_sha256=p['control_binary_sha256'],actual_candidate_launch_verified=True,
 all_physical_inputs_and_output_IDs_verified=True,actual_complete_target_module_verified=True,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],
 PP_positive_context_means=sum(x['PP_delta_percent']>0 for x in a['per_context']),PP_positive_both_pairs=sum(x['PP_positive_pairs']==2 for x in a['per_context']),
 AR_negative_context_means=sum(x['AR_delta_percent']<0 for x in a['per_context']),
 small_positive_retained=True,no_minimum_gain_cutoff=True,no_posthoc_context_fit=True,
 stable_PP_benefit_proven=False,strict_AR_noninferiority_proven=False,causal_AR_loss_proven=False,
 decision='Retain the observed small aggregate PP positive and every opposing order sample. Keep output-address candidate private: PP order signs disagree and AR guard is negative in both orders. No unchanged retry or fitted context cutoff. R584 remains selected.',
 selected='R584',selected_normal_changed=False,MTP_optimization_paused=True,new_precision_narrowing=False,quality_assessed=False,
 artifact_hashes_verified=148,exact_independent_CPU_replay=True,external_two_scans_passed=True,
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release.get('at',release.get('released_at')),
 CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'],CPU_limit_C=100,
 leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_lock_or_port_checks_claimed=False,
 actual_driver_seconds=read(H/'actual-window-driver-result.json')['elapsed_s'],future_grant=False,
 no_owned_GPU_work_remaining=True,goal_complete=False,
 profile_attribution_sha256=sha(H/'profile-attribution.json'),analysis_sha256=sha(H/'analysis.json'),
 result_scope='Same private binary/path original-model C1AR full2K..256K ABBA,PP2048/chunk2048/TG128,noMTP. Not a new normal-R584 composition benchmark.')
assert receipt['actual_buffer_calls']==[0,4608]
(H/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
public=R/'docs/development/validation/qwen-output-q8-address-model256k-2026-10-30.json';public.write_bytes((H/'result.json').read_bytes())
report=['<!-- SPDX-License-Identifier: MIT -->','# Q8 output original-model full256K comparison — R601','',
'All eight actual commands, per-case checks, frozen review and driver exit 0. The exact saved reviewer is replayed on CPU after collection; all 148 artifact hashes and two external retirement scans pass. All 770 frontiers, physical inputs and output IDs pass. The same saved R599 captured executable/path is used OFF/ON; no kernel is recompiled. This measures the candidate against its matched control, not a fresh normal-R584 composition curve.','',
'Canonical C1 AR corpus-walk-core, PP2048/chunk2048/TG128, no MTP, RAM/live/SSD reuse off, same full physical corpus and capacity/yarn. Two separate diagnostic full profiles, two complete warmups and four full ABBA walks cover every 2K frontier through256K. No warmup/slow sample is discarded after inspection.','',
'## Decision and aggregate','',
'| Phase | Control tok/s | Candidate tok/s | Aggregate delta | Pair a | Pair b |','|---|---:|---:|---:|---:|---:|']
for phase in ['PP','AR']:
 z=a['aggregate'][phase];pairs=a['whole_curve_pair_delta_percent'][phase]
 report.append(f"| {phase} | {z['control_tps']:.6f} | {z['candidate_tps']:.6f} | {z['delta_percent']:+.6f}% | {pairs['a']:+.6f}% | {pairs['b']:+.6f}% |")
report += ['',receipt['decision'],'',
'There are 71/128 positive PP context means, only four positive in both pairs, and 108/128 negative AR means. The earlier R600 short-curve positive remains retained. Neither a minimum-gain veto nor a post-hoc context threshold is used. AR dispatch is unchanged; the observed negative guard does not establish its cause. The old approximately800 PP long-context collapse does not recur.','',
'## All measured contexts','',
'Each PP number describes the next physical2048-token chunk at that frontier, not a bulk prompt rate. AR is the corresponding TG128 window. Means combine both matched walks by time.','',
'| Context | PP control | PP candidate | PP delta | AR control | AR candidate | AR delta |','|---:|---:|---:|---:|---:|---:|---:|']
for z in a['per_context']:
 report.append(f"| {z['context']} | {z['control']['PP']:.3f} | {z['candidate']['PP']:.3f} | {z['PP_delta_percent']:+.4f}% | {z['control']['AR']:.4f} | {z['candidate']['AR']:.4f} | {z['AR_delta_percent']:+.4f}% |")
report += ['', '[All exact values and pair signs](OUTPUT-Q8-ADDRESS-MODEL256K-R601.csv). [Every warmup and measured sample](OUTPUT-Q8-ADDRESS-MODEL256K-R601-SAMPLES.csv).','',
'## Actual route and closure','',
'Profiles reach 4608 native output calls with buffer OFF and 4608 buffer calls with it ON. Other normalized geometry/counts and decode dispatch agree; expected complete target GPU modules match actual capture. Diagnostic operator/family/kernel/span deltas and signed residual are retained separately and are not model throughput or a resource-cause claim. Full outputs are compared to the retained reference and each other; parent parity does not prove original-F32 or Terminal Bench quality. No new quantization or precision narrowing is introduced.','',
f"CPU/GPU peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f} C, CPU bound100 C. Driver {receipt['actual_driver_seconds']:.3f} s. Strong `{v['strong_sha256']}`; release `{v['release_sha256']}`. Under the owner waiver, leases and ports are empty: no lock/port check is claimed. Both external scans precede the exact local CPU replay. No owned GPU workload/future grant remains.",'',
'[Receipt](../../../../../development/validation/qwen-output-q8-address-model256k-2026-10-30.json).','']
(D/'OUTPUT-Q8-ADDRESS-MODEL256K-R601.md').write_text('\n'.join(report))
# Closed scope only; no next GPU admission is inferred.
f=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json';c=read(f)
assert c['active_gpu_window']['plan_sha256']==receipt['plan_sha256']
c['r601_result']=dict(receipt=str(public.relative_to(R)),sha256=sha(public),aggregate=a['aggregate'],normal_promoted=False,private_signal_retained=True)
c['latest_release']=dict(label=p['label'],plan_sha256=receipt['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=148,future_grant=False)
c['active_gpu_window']=c['active_runtime']=None;c['owned_gpu_work_remaining']=False
c['goal_complete']=c['goal_achieved']=False
c['latest_completed_block']='R601 full256K same-binary qualification closed;148hash/exact CPUreplay/external checks pass;small PP positive retained,AR guard prevents normal promotion'
c['next_available_safe_action']='Finish exact-object R604 qualifier protocol/loaded-image checks,then freeze and run one bounded Q8 AR component comparison;R584 selected,MTP paused.'
f.write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(dict(passed=True,all_commands=8,hashes=148,full_context_points=128,aggregate=a['aggregate'],normal_selected='R584',GPU_scope_closed=True)))
