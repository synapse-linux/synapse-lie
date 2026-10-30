# SPDX-License-Identifier: MIT
"""Publish every matched model sample and preserve the unresolved guard/order signs."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,value):Path(p).write_text(json.dumps(value,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');a=read(H/'analysis.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');d=read(root/'independent-review.json')
replay=read(H/'independent-exact-CPU-replay.json');ext=read(H/'external-check.json')
assert all(x['passed']for x in [v,a,s,release,d,replay,ext])
assert len(s['commands'])==8 and all(x['actual_exit_code']==0 for x in s['commands'])and s['independent_review_exit_code']==0
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']==148
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==ext['release_sha256']and not release['future_grant']
assert len(ext['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in ext['scans'])
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
assert d['actual_tap_cache_launches_verified']and[x['actual_tap_cache_calls']for x in d['profiles']]==[0,144]
assert all(x['target_calls']==144 for x in d['profiles'])and d['profiles'][0]['decode_counts']==d['profiles'][1]['decode_counts']
assert d['profile_ledgers'][0]['closure_residual_ns']==0
assert a['aggregate']['PP']['delta_percent']>0 and a['per_context'][-1]['PP_delta_percent']<0
assert a['whole_curve_pair_delta_percent']['PP']['a']<0<a['whole_curve_pair_delta_percent']['PP']['b']
assert a['whole_curve_pair_delta_percent']['AR']['b']<0<a['whole_curve_pair_delta_percent']['AR']['a']
next_step='Keep the small positive component/model aggregate as a retained private candidate,without a minimum gain floor. Qualify the same OFF/ON prefill route through the complete256K context curve with unchanged AR guard before any context-specific or normal-default admission. No unchanged short8K retry or post-hoc cutoff. R584 remains selected;MTP stays paused;2300PP/37AR and broader P01/P05/E/F remain open.'
decision=dict(small_positive_retained=True,arbitrary_gain_floor=None,aggregate_PP_delta_percent=a['aggregate']['PP']['delta_percent'],
 actual_contexts=[x['context']for x in a['per_context']],favorable_PP_pairs=sum(x['PP_positive_pairs']for x in a['per_context']),PP_pairs=8,
 order_pairs=a['whole_curve_pair_delta_percent'],model_benefit_proven=False,strict_AR_noninferiority_proven=False,
 unchanged_AR_dispatch_verified_in_diagnostic=True,causal_AR_regression_established=False,
 normal_default_promoted=False,selected='R584',context_cutoff_fitted_post_hoc=False,unchanged_short_retry_planned=False,
 reason='PP aggregate +0.0037319% is retained,not rounded to zero or vetoed by a gain floor. PP whole-curve pair signs oppose;8K mean is negative. AR aggregate -0.0053258% also has opposite order signs. A broad model speedup or causal AR slowdown is not established.',next=next_step)
result=dict(a,schema='lie.qwen.ssm-tap-cache.model8k.v1',label=p['label'],decision=decision,selected='R584',
 actual_GPU_test=True,actual_model_launch_verified=True,actual_candidate_profile_calls=144,
 operator_numerical_lineage='R609/R610 exact26-function GPU image;only one host symbol renamed,with C17 shared model selector',
 numerical_kernel_recompiled=False,private_products_same_binary=True,private_products_same_executable_path=True,
 original_model_physical_IDs_and_full_reference_output_IDs_verified=True,new_precision_narrowing=False,
 task_quality_assessed=False,source_sha256=p['source_sha256'],source_commit=p['source_commit'],
 admission=read(root/'admission.json'),released_at=release['released_at'],
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],artifact_hashes_verified=148,
 exact_saved_CPU_replay=True,external_two_scans_pass=True,external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
 actual_driver=read(H/'actual-window-driver-result.json'),method_negative_controls=205,
 invalid_fresh_states_rejected=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),CPU_CTests=10,ASan_UBSan_LSan=True,
 actual_command_exits=s['commands'],frozen_review_actual_exit=0,preflight_actual_exits=read(root/'admission.json')['preflight_exits'],
 normal_default_changed=False,MTP_optimization_paused=True,leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
 model_payload_hashed=False,foreign_cleanup=False,owned_GPU_work_remaining=False,future_grant=False,goal_complete=False)
put(H/'decision.json',decision);put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-tap-cache-model8k-2026-10-30.json';put(receipt,result)
shutil.copyfile(H/'samples.csv',D/'SSM-TAP-CACHE-MODEL8K-R611-SAMPLES.csv')
shutil.copyfile(H/'profile-attribution.json',D/'SSM-TAP-CACHE-MODEL8K-R611-PROFILE.json')
rows=['| Context | Parent PP | Candidate PP | PP change | Parent AR | Candidate AR | AR change |','|---|---:|---:|---:|---:|---:|---:|']
for x in a['per_context']:
 rows.append(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.5f} | {x['candidate']['AR']:.5f} | {x['AR_delta_percent']:+.6f}% |")
runrows=['| Run | PP tok/s | AR tok/s |','|---|---:|---:|']
for n,x in a['run_rates'].items():runrows.append(f"| {n} | {x['PP']:.6f} | {x['AR']:.6f} |")
t='\n'.join(rows);runstable='\n'.join(runrows)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# SSM coefficient reuse: actual original-model corpus-walk R611

The original-model functional gate passes. The small PP aggregate positive
is retained as evidence, but a model speedup is not established: the two
ordering comparisons have opposite signs and the8K mean regresses. Keep the
candidate private; R584 remains selected. MTP stays paused.

{t}

Rates are tok/s. Same-binary aggregate over all measured frontiers:
PP {a['aggregate']['PP']['control_tps']:.6f} to{a['aggregate']['PP']['candidate_tps']:.6f}
({a['aggregate']['PP']['delta_percent']:+.7f}%); ordinary AR
{a['aggregate']['AR']['control_tps']:.6f} to{a['aggregate']['AR']['candidate_tps']:.6f}
({a['aggregate']['AR']['delta_percent']:+.7f}%). These are actual unprofiled
model measurements, separate from R610's complete-operator milliseconds.

{runstable}

PP paired curve changes are{a['whole_curve_pair_delta_percent']['PP']['a']:+.6f}%
and{a['whole_curve_pair_delta_percent']['PP']['b']:+.6f}%; AR paired changes
are{a['whole_curve_pair_delta_percent']['AR']['a']:+.6f}% and
{a['whole_curve_pair_delta_percent']['AR']['b']:+.6f}%. There is no minimum-gain
floor, slow-sample exclusion, or fitted context cutoff. All24 unprofiled
frontiers, including the two declared process-warmup walks, remain in the
[complete sample table](SSM-TAP-CACHE-MODEL8K-R611-SAMPLES.csv).

## Fixed model protocol and actual caller proof

Original Qwen3.8 Flash-Next Q2, fixed physical token IDs, C1 AR/noMTP:
`--suite corpus-walk-core --prefill-chunk 2048 --ctx-start 2048 --ctx-max 8192
--step-incr 2048 --gen-tokens 128 --users 1 --warmups 0 --repetitions 1
--ctx-alloc 262273 --rope-scaling yarn2 --ignore-eos --kv-live-session-cache off
--kv-cache-ram-mb 0 --restore auto`.
Frozen token/output paths and the existing snapshot/reset policy are identical
to R600. Two8K/TG1 traces validate actual selection before two process-warmup
walks and the measured control/candidate/candidate/control sequence. Both arms
use the same captured executable, path, GPU module and process-lifetime policy;
only `LIE_DIAG_SSM_TAP_CACHE=0/1` differs. Model payload remains read-only and is
never hashed for this window.

The immutable R609/R610 numerical object is reused without kernel compilation.
One host C ABI symbol is renamed and an actual direct caller plus a C17 selector
are linked into the common model/core archives used by bench and server. All25
native GPU functions/full metadata, all12 retained native host bodies and the
other35 complete GPU images stay exact. The selector admits only the measured
2048-row M16384/K2560 original-Q8 envelope, with valid native buffer plan,
alignment and disjoint checked spans. AR, tails and other shapes retain native
fallback; a selected candidate error never retries the native numerical path.
Ten CPU tests, including ASan/UBSan/LSan, exercise the actual caller;205 method
refusals and{result['invalid_fresh_states_rejected']} fresh-state refusals pass.

The actual candidate trace reaches144 target calls,36 per2048-token chunk,
with native block256/grid16x64. Other kernel counts/geometries and ordinary AR
counts match after the declared target renaming. The entire loaded target
module matches its frozen image in both roles. Every physical prefix and the
full128 output-ID sequences agree with the retained reference; this is not a
task-quality gate or a general numerical-quality claim.

## Diagnostic interval closure and interpretation

The two profiles close the complete signed kernel/union/overlap/gap/span
ledger with zero residual. Target SSM projection sum changes by
{a['profile_operator_delta_ns']/1e6:+.6f}ms across four chunks; full prefill
kernel sum changes by{a['profile_kernel_delta_ns']/1e6:+.6f}ms and span by
{a['profile_span_delta_ns']/1e6:+.6f}ms. Unchanged families also vary. Do not call
the trace's target saving the model speedup, nor identify DRAM bandwidth,
occupancy or a physical cause from static load counts. The complete
[signed profile ledger](SSM-TAP-CACHE-MODEL8K-R611-PROFILE.json) retains all
counterevidence. Throughput comes exclusively from the unprofiled walks above.

All8 model commands, masked preflights, frozen review and driver exit0.
All148 collected hashes verify, with an independent exact saved CPU replay.
Two external scans find owned PID/start/groups absent, KFD empty and exact
boot/model-stat/registry receipt links. Scans precede CPU replay; no later scan
is claimed. CPU/GPU peaks are{a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f} C, CPU limit100 C.
Locks/ports are owner-waived, with none claimed checked. No remote build,
install, tuning, conversion, foreign cleanup or future grant occurs.

Next: {next_step}

Strong SHA256 `{v['strong_sha256']}`.
Release SHA256 `{v['release_sha256']}`.
[Result receipt](../../../../../development/validation/qwen-ssm-tap-cache-model8k-2026-10-30.json).
'''
(D/'SSM-TAP-CACHE-MODEL8K-R611.md').write_text(text)
state=H.parent/'CURRENT.json';x=read(state)
latest=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=148,future_grant=False)
for k in ['latest_release','latest_actual_release','latest_remote_window','latest_window']:x[k]=latest
for k in ['active_gpu_window','active_runtime']:x[k]=None
for k in ['last_completed_block','latest_completed_block']:x[k]='R611 actual-model8K gate complete;148hash/exact CPU replay/two external scans;small PP aggregate retained,opposite order signs,normal/long gate open'
for k in ['next','next_action','next_available_safe_action','current_work']:x[k]=next_step
x['r611']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,actual_model_launch_verified=True,aggregate=a['aggregate'],decision=decision)
x['current_goal_turn_classification']='progress:R611 shared C17/caller built;10CPU/205method/fresh-state gates;actual model profiles/warmup/ABBA,148hash/exact CPU replay/strong/release/two scans'
x['owned_gpu_work_remaining']=False;x['goal_complete']=x['goal_achieved']=False;put(state,x)
prov=R/'third_party/gufo/qwen-ssm-q8-tap-cache-qualification.json';x=read(prov)
x.update(model_caller_integrated=True,model_caller_scope='Private same-binary R611 C17 shared bench/server caller; normal default remains R584',private_original_model_qualification=dict(receipt=str(receipt.relative_to(R)),actual_launch_verified=True,context_through=8192,normal_default_changed=False,model_speedup_proven=False,small_positive_retained=True))
put(prov,x)
print(json.dumps(dict(passed=True,model_gate_passed=True,aggregate=a['aggregate'],selected='R584',long_context_gate_pending=True)))
