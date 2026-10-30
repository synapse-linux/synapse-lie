# SPDX-License-Identifier: MIT
"""Publish the matched model comparison without fitting signs or hiding samples."""
import csv,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');a=read(H/'analysis.json')
s=read(r/'strong-closure.json');release=read(r/'release.json');q=read(r/'independent-review.json')
replay=read(H/'independent-exact-CPU-replay.json');ext=read(H/'external-check.json')
assert all(x['passed']for x in (v,a,s,release,q,replay,ext))
assert len(s['commands'])==8 and all(x['actual_exit_code']==0 for x in s['commands'])and s['independent_review_exit_code']==0
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==ext['release_sha256']and not release['future_grant']
assert len(ext['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in ext['scans'])
for name,w in p['analysis_source_sha256'].items():assert sha(R/name)==w,name
for name,w in p['source_sha256'].items():assert sha(R/name)==w,name
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
assert q['actual_lds_colour_launches_verified']and[x['actual_lds_colour_calls']for x in q['profiles']]==[0,144]
assert all(x['target_calls']==144 for x in q['profiles'])and q['profiles'][0]['decode_counts']==q['profiles'][1]['decode_counts']
assert q['profile_ledgers'][0]['closure_residual_ns']==0
pp=a['aggregate']['PP']['delta_percent'];order=a['whole_curve_pair_delta_percent']['PP']
consistent=pp>0 and all(value>0 for value in order.values())
if consistent:
 verdict='Matched PP aggregate and both whole-curve order pairs improve; retain for the full256K curve before any normal/context-specific admission.'
 next_step='Qualify this exact private OFF/ON caller through the full2K-256K curve with the same PP2048/chunk2048/TG128 C1AR protocol and unchanged AR guard. Preserve the small positive without a minimum gain floor;R584 remains selected and MTP stays paused.'
elif pp>0:
 verdict='The PP aggregate positive is retained,but order/cell counterevidence prevents a broad model gain claim.'
 next_step='Inspect the matched model order/cell counterevidence and signed profile closure before choosing a distinct follow-up;no unchanged short retry or fitted cutoff. Retain the small component positive privately,R584selected,MTPpaused.'
else:
 verdict='The matched model PP aggregate does not improve;the component positive is retained separately and the private model path is not promoted.'
 next_step='Use the signed current-model profile ledger to identify the lost component saving or broader confound before selecting one distinct adaptation. Do not retry this unchanged short comparison or fit a context cutoff;R584selected,MTPpaused.'
decision=dict(model_PP_benefit_consistent_across_order_pairs=consistent,small_component_positive_retained=True,
 aggregate_positive_retained=pp>0,arbitrary_gain_floor=None,normal_default_promoted=False,
 context_cutoff_fitted_post_hoc=False,unchanged_short_retry_planned=False,ordinary_AR_dispatch_changed=False,
 causal_AR_change_established=False,reason=verdict,next=next_step)
result=dict(a,schema='lie.qwen.ssm-lds-colour.model8k.v1',label=p['label'],decision=decision,
 actual_GPU_test=True,actual_original_model_test=True,actual_model_launch_verified=True,
 actual_candidate_profile_calls=144,numerical_kernel_recompiled=False,exact_R620_R621_module=True,
 same_binary_OFF_ON=True,shared_C17_selector=True,shared_bench_server_captured_fatbin=True,
 original_model_physical_IDs_and_full_reference_output_IDs_verified=True,new_precision_narrowing=False,
 source_sha256=p['source_sha256'],source_commit=p['source_commit'],admission=read(r/'admission.json'),
 released_at=release['released_at'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 artifact_hashes_verified=v['artifact_hashes_verified'],exact_saved_CPU_replay=True,external_two_scans_pass=True,
 external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
 actual_driver=read(H/'actual-window-driver-result.json'),method_negative_controls=205,
 invalid_fresh_states_rejected=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),CPU_CTests=20,
 ASan_UBSan_LSan=True,actual_command_exits=s['commands'],frozen_review_actual_exit=0,
 preflight_actual_exits=read(r/'admission.json')['preflight_exits'],selected='R584',normal_default_changed=False,
 MTP_optimization_paused=True,leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
 model_payload_hashed=False,foreign_cleanup=False,owned_GPU_work_remaining=False,future_grant=False,goal_complete=False)
put(H/'decision.json',decision);put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-lds-colour-model8k-2026-10-30.json';put(receipt,result)
shutil.copyfile(H/'samples.csv',D/'SSM-LDS-COLOUR-MODEL8K-R622-SAMPLES.csv')
shutil.copyfile(H/'profile-attribution.json',D/'SSM-LDS-COLOUR-MODEL8K-R622-PROFILE.json')
rows=['| Context | Parent PP | Candidate PP | PP change | Parent AR | Candidate AR | AR change |','|---|---:|---:|---:|---:|---:|---:|']
for x in a['per_context']:rows.append(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.5f} | {x['candidate']['AR']:.5f} | {x['AR_delta_percent']:+.6f}% |")
rr=['| Run | PP tok/s | AR tok/s |','|---|---:|---:|']
for name,x in a['run_rates'].items():rr.append(f"| {name} | {x['PP']:.6f} | {x['AR']:.6f} |")
t='\n'.join(rows);rt='\n'.join(rr)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R622: actual original-model LDS-layout comparison

{verdict} R584 remains selected,MTPpaused. No speed target is declared met.
This is R621's actual shared-core model follow-up,not an isolated operator test.

{t}

Rates are tok/s. Matched unprofiled aggregate PP:
{a['aggregate']['PP']['control_tps']:.6f} to{a['aggregate']['PP']['candidate_tps']:.6f}
({pp:+.6f}%);ordinary AR:{a['aggregate']['AR']['control_tps']:.6f}
to{a['aggregate']['AR']['candidate_tps']:.6f}({a['aggregate']['AR']['delta_percent']:+.6f}%).
PP whole-curve paired changes:{order['a']:+.6f}%/{order['b']:+.6f}%.
AR paired changes:{a['whole_curve_pair_delta_percent']['AR']['a']:+.6f}%/
{a['whole_curve_pair_delta_percent']['AR']['b']:+.6f}%. Ordinary AR GPU dispatch
is unchanged;its rate change is a measured guard,not an isolated decode gain.

{rt}

[All24 unprofiled frontiers,including the two declared process warmups](SSM-LDS-COLOUR-MODEL8K-R622-SAMPLES.csv)
remain published. No slow sample is excluded,no minimum gain floor or fitted
context cutoff is used. Profile durations below are separate from throughput.

## Fixed protocol and real integration

Original Qwen3.8 Flash-Next antirez Q2,fixed physical IDs,C1AR,noMTP:
`--suite corpus-walk-core --prefill-chunk 2048 --ctx-start 2048 --ctx-max 8192
--step-incr 2048 --gen-tokens 128 --users 1 --warmups 0 --repetitions 1
--ctx-alloc 262273 --rope-scaling yarn2 --ignore-eos --kv-live-session-cache off
--kv-cache-ram-mb 0 --restore auto`.
The same captured executable/path/module is used OFF/ON;only private
`LIE_DIAG_SSM_LDS_COLOUR=0/1` changes. Snapshot/reset semantics and output
lengths match the established R611/R600 method. Original payload remains read-
only and is not hashed. Two8K/TG1 profiles precede two process warmups and
control/candidate/candidate/control walks. Whole2400s/CPU100C bounds hold.

The qualified R620/R621 numerical module is reused without kernel compilation.
Its25native functions/full metadata,12retained host bodies and35other complete
GPUimages stay exact. Bench/server/captured client share the model/core archive
and fatbin. One direct model enqueue and a shared C17 exact2048-row
M16384/K2560/channels10240/taps4 borrowed-span/shape/alignment/non-overlap plan
select the new path. The historical coefficient candidate forwards to this
same C17 envelope;policy is not duplicated. Other shapes/tails/AR retain native
fallback;selected enqueue failures never retry native numerical work.
20normal/sanitizer caller tests,205method refusals and31fresh/recovery-state
controls pass. The failed R621 frozen review remains failed;its corrected
hash-verified complete CPU replay establishes the numeric prerequisite.

The actual candidate profile executes144LDS-colour calls,36 per2048-token
chunk,with native256threads/grid16x64. Complete target-module identities,
all other kernel counts/geometries and ordinary AR counts match. All physical
prefixes and full128 output-ID streams match the retained reference. This is
not a task-quality assessment or a new model precision/quantization policy.

## Measured attribution and closure

Target SSM projection sum changes by{a['profile_operator_delta_ns']/1e6:+.6f}ms
across four chunks. Complete prefill kernel sum changes by
{a['profile_kernel_delta_ns']/1e6:+.6f}ms and span by{a['profile_span_delta_ns']/1e6:+.6f}ms.
The [complete signed kernel/union/overlap/gap/span ledger](SSM-LDS-COLOUR-MODEL8K-R622-PROFILE.json)
closes with zero residual. The target change is only{a['profile_operator_delta_ns']/1e6:+.6f}ms across four
chunks;the full profiled span changes{a['profile_span_delta_ns']/1e6:+.6f}ms,opposite to the unprofiled
PP comparison. The isolated R621 gain is therefore not independently reproduced
in magnitude by this single pair of instrumented model traces. Retain this
counterevidence;no causal resource/bank-conflict explanation is established.
Unchanged families and inter-kernel gaps remain
visible;the profile saving is not the unprofiled model speedup. No bandwidth,
occupancy or physical LDS bank-conflict cause is inferred from these timings.

All8model commands,both masked preflights,frozen review,driver,collection and
exact saved CPU replay exit0. All{v['artifact_hashes_verified']} collected hashes verify.
Two external scans verify owned PID/start/groups absent,KFDempty and exact
boot/registry/receipt/model-stat links. These scans precede CPU replay;no later
scan is claimed. CPU/GPU peaks{a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f}C.
Owner-waived leases=[],ports=[];no waived check claimed. No remote build,
install,tuning,conversion,foreign cleanup or future grant;no own GPU work remains.

Next:{next_step}

Plan SHA256:`{sha(H/'window-plan.json')}`.
Strong:`{v['strong_sha256']}`.
Release:`{v['release_sha256']}` at`{release['released_at']}`.
[Machine-readable result](../../../../../development/validation/{receipt.name}).

Direct test evidence:

- [CPU build and20-test command exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/host-commands.json).
- [Shared-client/module preservation proof](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/source-and-shared-client-check.json).
- [205 rejecting method controls](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/method-checks.json).
- [Collected artifact/closure verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/verification.json).
- [Exact saved reviewer CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r622-ssm-lds-colour-model8k/independent-exact-CPU-replay.json).
'''
(D/'SSM-LDS-COLOUR-MODEL8K-R622.md').write_text(text)
c=H.parent/'CURRENT.json';state=read(c)
latest=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,actual_exit_code=0,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=v['artifact_hashes_verified'],future_grant=False,receipt=str(receipt.relative_to(R)))
for key in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):state[key]=dict(latest)
for key in ('active_gpu_window','active_runtime'):state[key]=None
for key in ('latest_completed_block','last_completed_block'):state[key]='R622 actual shared-core original-model8K profiles/warmups/ABBA/review/closure/replay complete;all samples and signed attribution published;R584selected,MTPpaused'
for key in ('next','next_action','current_work'):state[key]=next_step
state['r622']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,actual_original_model_test=True,actual_candidate_launches=144,aggregate=a['aggregate'],decision=decision)
state['current_goal_turn_classification']='progress:R622 shared C17 model selector/refactor20CPUtests/205method/31fresh controls;real original-model traces,warmups,ABBA and independent closure/replay'
state['owned_gpu_work_remaining']=False;state['goal_complete']=state['goal_achieved']=False;put(c,state)
prov=R/'third_party/gufo/qwen-ssm-lds-colour-qualification.json';vprov=read(prov)
vprov['private_shared_model_qualification']=dict(receipt=str(receipt.relative_to(R)),actual_launch_verified=True,context_through=8192,normal_default_changed=False,decision=decision)
put(prov,vprov)
print(json.dumps(dict(passed=True,aggregate=a['aggregate'],decision=decision,selected='R584')))
