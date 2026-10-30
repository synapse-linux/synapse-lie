# SPDX-License-Identifier: MIT
"""Close automatic delivery evidence; retain PP benefit and unresolved AR guard."""
import base64,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');r=H/p['label'];a=read(H/'analysis.json');v=read(H/'verification.json')
d=read(r/'independent-review.json');release=read(r/'release.json');strong=read(r/'strong-closure.json')
b=read(E/'r590-iq2-global32-normal-preparation/build-receipt.json')
assert a['passed']and a['automatic_normal_functional_gate_passed']and v['passed']
assert read(H/'replay-thermal/result.json')['exit_code']==read(H/'analysis-thermal/result.json')['exit_code']==0
assert a['aggregate']['PP']['delta_percent']>0 and all(x>0 for x in a['whole_curve_pair_delta_percent']['PP'].values())
assert a['aggregate']['AR']['delta_percent']<0 and all(x<0 for x in a['whole_curve_pair_delta_percent']['AR'].values())
measured=[x for x in d['runs']if x['performance_assessed']]
components={}
for key in ['prefill_ns','decode_ns','total_ns','checkpoint_capture_ns','checkpoint_restore_ns']:
 x,y=[sum(point[key]for run in measured if run['candidate']is arm for point in run['points'])for arm in [False,True]]
 components[key]=dict(control_ns=x,candidate_ns=y,delta_ns=y-x)
guard=dict(passed=True,diagnosis_complete=False,ordinary_AR_dispatch_unchanged=True,
 original_output_ID_vectors_match=True,native_numerical_functions_and_metadata_exact=True,
 normal_C17_owner_and_executor_archives_exact=True,
 timed_guard_regresses_in_both_order_pairs=True,causal_AR_regression_established=False,
 all_unprofiled_components=components,
 separate_profile_AR_interval_totals=[x['decode']for x in d['profiles']],
 separate_profile_single_decode_is_not_TG128=True,
 observation_clock_samples_not_bound_to_each_unprofiled_decode_interval=True,
 measured_DRAM_or_frequency_cause_established=False,
 current_control_composition='R58436images;R59037images;only qualified early IQ2 caller/numerical entry is changed and other35complete images match.',
 next_distinct_action='CPU-audit a composition-matched native/global32 control with identical numerical images before any new model scope;do not rerun this unchanged comparison or fit a context cutoff.',
 quality_assessed=False,GPU_or_model_command_repeated=False)
write(H/'AR-guard-diagnosis.json',guard)
decision=dict(passed=True,state='AUTOMATIC_FUNCTIONAL_GATE_PASSED_PP_POSITIVE_AR_GUARD_PENDING',
 automatic_normal_functional_delivery_verified=True,automatic_normal_delivery_accepted=False,
 selected_normal_artifact_changed=False,selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',
 PP_small_positive_retained=True,AR_guard_pending=True,negative8K_cell_retained=True,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],
 no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,excluded_samples=0,
 no_noise_or_causal_resource_claim=True,unchanged_AR_dispatch_is_not_nonregression_proof=True,
 no_unchanged_GPU_retry=True,MTP_optimization_paused=True,future_grant=False,broader_goal_complete=False)
write(H/'decision.json',decision)
receipt=dict(passed=True,GPU_used=True,original_model_inference=True,label=p['label'],plan_sha256=sha(H/'window-plan.json'),
 actual_admission=read(r/'admission.json'),released_at=release['released_at'],command_exit_codes=[x['actual_exit_code']for x in strong['commands']],
 independent_frozen_review_exit_code=0,artifact_hashes_verified=v['artifact_hashes_verified'],exact_saved_review_CPU_replay=True,
 actual_automatic_global32_calls=192,native_tail_calls_per_profile=384,native_late_calls_per_profile=192,
 original_model_frontiers=26,full128ID_vectors_checked=24,profile16K_TG1_outputs_checked=2,
 private_global32_overrides_OFF_both_arms=True,actual_selected_whole_loaded_images_verified=True,
 complete_loaded_module_inventory_proven=False,source_formats_values_rounding_and_math_preserved=True,
 new_precision_narrowing=False,ordinary_AR_dispatch_unchanged=True,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],per_context=a['per_context'],run_rates=a['run_rates'],
 automatic_normal_functional_delivery_verified=True,automatic_normal_delivery_accepted=False,
 normal_selected_artifact_changed=False,selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',
 PP_small_positive_retained=True,AR_guard_pending=True,all_cell_noninferiority_proven=False,
 no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,excluded_samples=0,
 profile_operator_delta_ns=a['profile_operator_delta_ns'],profile_span_delta_ns=a['profile_span_delta_ns'],
 profile_timing_is_not_throughput=True,causal_resource_explanation_established=False,
 external_two_scans_passed=True,external_checker_result='external-check-r591.json',
 original_frozen_external_checker_exit_code=1,original_frozen_external_checker_unchanged=True,
 separate_corrected_checker_changes_only_base_path=True,corrected_checker_exit_code=0,
 no_GPU_model_or_archive_transfer_repeated=True,scans_before_GPU_masked_CPU_replay=True,
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],lease_policy=p['lease_policy'],leases=[],ports=[],
 CPU_limit_C=100,CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'],
 method_CPU_refusals=len(read(H/'method-checks.json')['negative_controls']),
 fresh_state_CPU_refusals=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),unchanged_owner_helpers=24,
 decision=str((H/'decision.json').relative_to(R)),decision_sha256=sha(H/'decision.json'),
 AR_guard_diagnosis=str((H/'AR-guard-diagnosis.json').relative_to(R)),AR_guard_diagnosis_sha256=sha(H/'AR-guard-diagnosis.json'),
 quality_assessed=False,MTP_optimization_paused=True,current_owned_GPU_work_remaining=False,future_grant=False,broader_goal_complete=False)
receipt_path=R/'docs/development/validation/qwen-iq2-global32-normal8k-2026-10-30.json';write(receipt_path,receipt);write(H/'result.json',receipt)
dest=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
shutil.copyfile(H/'samples.csv',dest/'IQ2-GLOBAL32-NORMAL8K-R591-SAMPLES.csv')
table='\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.4f}% |"for x in a['per_context'])
report=f"""<!-- SPDX-License-Identifier: MIT -->
# Automatic original-IQ2 global32 model delivery — R591

The automatic functional gate passes, and the small PP benefit is retained.
Normal selection remains R584 because the ordinary-AR guard is unresolved.
MTP optimization stays paused. No arbitrary gain floor or fitted context cutoff.

Saved normal R584 versus normal R590, both private global32 overrides OFF;
original physical corpus, C1 AR/noMTP, PP2048/chunk2048/TG128, capacity262273,
RAM0/liveOFF/SSD0. Two process warmups and four ABBA walks at2/4/6/8K;
two separate16K/TG1profiles verify early selection and late native fallback.

| Context | R584 PP | R590 PP | PP change | R584 AR | R590 AR | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}

Equal-token whole PP {a['aggregate']['PP']['control_tps']:.6f} to
{a['aggregate']['PP']['candidate_tps']:.6f}t/s,
{a['aggregate']['PP']['delta_percent']:+.6f}%;order pairs
{a['whole_curve_pair_delta_percent']['PP']['a']:+.6f}/
{a['whole_curve_pair_delta_percent']['PP']['b']:+.6f}%.
Both candidate full-curve PP samples exceed both controls. The negative8K
cell and every opposed per-cell pair remain. All24warm/measured samples are saved.

Ordinary AR {a['aggregate']['AR']['control_tps']:.6f} to
{a['aggregate']['AR']['candidate_tps']:.6f}t/s,
{a['aggregate']['AR']['delta_percent']:+.6f}%;order pairs
{a['whole_curve_pair_delta_percent']['AR']['a']:+.6f}/
{a['whole_curve_pair_delta_percent']['AR']['b']:+.6f}%.
This is an unresolved guard. Identical dispatch, native functions and output IDs
do not prove that this measured loss is noise. Across the two measured walks,
new-suffix PP saves9.617723ms and decode adds48.553542ms. Total job duration
adds40.363979ms; checkpoint capture adds3.318315ms and restore saves0.020699ms.
These sums are retained component accounting, not causal attribution.

All8commands/masked preflights/frozen review/driver exit0,148artifact hashes,
24full128-IDvectors and two16K/TG1outputs pass. The automatic candidate launches
192global32calls only within its first four chunks;both arms retain384native
tails and192late native calls,with unchanged other geometry/decode counts.
Complete selected loaded images match. No complete loaded-module census or
new task-quality claim. Exact saved-review CPU replay passes unchanged.

Separate profiled operator delta {a['profile_operator_delta_ns']/1e6:+.6f}ms,
prefill span delta {a['profile_span_delta_ns']/1e6:+.6f}ms;all signed family,
chunk,gap/overlap ledgers remain and residual is0. The separate single-decode
profile interval is not the unprofiledTG128guard. Clock observations are not
bound to every unprofiled decode interval;no DRAM,clock or occupancy cause.

The frozen external checker retained the previous R589base path and correctly
refused this plan SHA after collection. Its bytes,failed exit and empty stdout
are retained. A separate checker changes only that base path;all original
model/boot/receipt/registry/KFD/owned identity/group conditions remain and two
scans pass. No GPU/model command,reviewer or archive transfer was repeated.

Strong {v['strong_sha256']};release {v['release_sha256']}.
CPU/GPU peaks {a['CPU_peak_C']}/{a['GPU_peak_C']}C;CPUlimit100C.
Leases=[]/owner-waived-five-fds,ports=[];no waived-lock or port claim.
No own job,FD,lease,waiter,reservation or future grant remains.

Next:CPU-audit a composition-matched native/global32control before another
model scope. R584 has36images and R590has37;the35other images and numerical
functions match. Composition is a prospective discriminator,not an established
cause. Preserve R589/R591PPpositives and both AR outcomes;no unchanged retry.
"""
(dest/'IQ2-GLOBAL32-NORMAL8K-R591.md').write_text(report)
record=dict(receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),GPU_used=True,
 automatic_normal_functional_gate_passed=True,automatic_normal_delivery_accepted=False,
 selected_normal_changed=False,PP_small_positive_retained=True,AR_guard_pending=True)
c=read(E/'CURRENT.json');c['r591']=record
for key in ['latest_remote_window','latest_actual_release','latest_release']:
 c[key]=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,external_result_file='external-check-r591.json')
c.update(active_runtime=None,active_gpu_window=None,owned_gpu_work_remaining=False,
 latest_completed_block='R591 automatic normal functional model gate closed;PPpositive retained,ARguard unresolved;R584selected',
 last_completed_block='R591 full original-model evidence and release closed',
 current_work='Resolve R591 ARguard with CPU source/image/composition discriminator;no unchanged model retry. R584selected,global32PPpositive retained,MTPpaused.',
 next='CPU-audit a composition-matched native/global32control with identical numerical images;then qualify only a distinct warranted scope.',
 next_action='Retain R589+0.078357% and R591+0.094274% PP without a floor;investigate R591AR-0.131488% in both orders before selected normal replacement.',
 last_goal_turn=dict(classification='progress',closed='R590source/products committed and R591actualmodel functional gate/results/release complete',goal_complete=False))
write(E/'CURRENT.json',c)
pr=R/'third_party/gufo/qwen-iq2-weight-address.json';q=read(pr);q['normal_GPU_qualification']=dict(record,actual_automatic_early_and_native_fallbacks_verified=True,model_selected=False);write(pr,q)
print(json.dumps(dict(passed=True,receipt=record,selected_normal_R584_retained=True,AR_guard_pending=True)),flush=True)
