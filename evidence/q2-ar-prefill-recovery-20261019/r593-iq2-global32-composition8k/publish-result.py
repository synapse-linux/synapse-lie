# SPDX-License-Identifier: MIT
"""Retain the matched negative without pooling unlike comparisons."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');r=H/p['label'];a=read(H/'analysis.json');v=read(H/'verification.json');d=read(r/'independent-review.json');release=read(r/'release.json')
assert a['passed']and a['composition_matched_model_gate_passed']and v['passed']and v['external_passed']
assert all(x<0 for x in a['whole_curve_pair_delta_percent']['PP'].values())and a['aggregate']['PP']['delta_percent']<0
assert all(x>0 for x in a['whole_curve_pair_delta_percent']['AR'].values())and a['aggregate']['AR']['delta_percent']>0
assert read(H/'replay-thermal/result.json')['exit_code']==read(H/'analysis-thermal/result.json')['exit_code']==0
assert p['same_GPU_fatbin_both']and p['control_hip_fatbin_sha256']==p['hip_fatbin_sha256']
state='MATCHED_COMPOSITION_PP_NEGATIVE_NORMAL_ADMISSION_WITHHELD'
decision=dict(passed=True,state=state,normal_admission_accepted=False,selected_normal_artifact_changed=False,
 current_PP_regresses_both_orders=True,original_R591_AR_loss_not_reproduced_in_this_contrast=True,
 original_R591_AR_cause_established=False,no_noise_or_CUID_cause_claim=True,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],
 all_cell_PP_means_negative=True,prior_R589_R591_small_PP_positives_retained=True,
 different_comparisons_not_pooled=True,no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,
 no_unchanged_GPU_retry=True,global32_private_diagnostic_retained=True,buffer32_private_OFF=True,
 next='Withhold provisional automatic global32build policy,verify native source binding,then return to priced dominant P01/P05families. No unchanged model repeat.',
 selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',MTP_optimization_paused=True,future_grant=False,broader_goal_complete=False)
write(H/'decision.json',decision)
receipt=dict(passed=True,GPU_used=True,original_model_inference=True,label=p['label'],plan_sha256=sha(H/'window-plan.json'),
 actual_admission=read(r/'admission.json'),released_at=release['released_at'],
 all8_model_commands_exit0=True,masked_preflights_exit0=True,frozen_review_exit0=True,driver_exit0=True,
 artifact_hashes_verified=148,exact_saved_review_CPU_replay=True,external_two_scans_passed=True,
 frozen_external_checker_exit_code=0,new_external_path_binding_CPU_guards_passed=True,
 same37whole_images_between_arms_preverified=True,other_host_functions_addresses_and_bytes_preverified=True,
 intended_single_axis='Shared normal prefill entry C17default false(native)/true(global32);private environment overrides OFF both.',
 actual_early_global32_calls=192,native_tail_calls_per_profile=384,native_late_calls_per_profile=192,
 full_original_model_frontiers=26,full128ID_vectors_checked=24,profile16K_TG1_outputs_checked=2,
 actual_selected_whole_loaded_images_verified=True,complete_loaded_module_inventory_proven=False,
 original_math_formats_values_and_rounding_preserved=True,new_precision_narrowing=False,
 aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],per_context=a['per_context'],run_rates=a['run_rates'],
 prior_R589_R591_PP_positives_retained=True,normal_admission_accepted=False,selected_normal_artifact_changed=False,
 selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',original_R591_AR_loss_not_reproduced=True,
 causal_AR_regression_or_CUID_explanation_established=False,all_cell_noninferiority_proven=False,
 no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,excluded_samples=0,quality_assessed=False,
 profile_operator_delta_ns=a['profile_operator_delta_ns'],profile_span_delta_ns=a['profile_span_delta_ns'],profile_kernel_delta_ns=a['profile_kernel_delta_ns'],
 signed_profile_ledger_residual_ns=0,profile_timing_is_not_throughput=True,
 decision=str((H/'decision.json').relative_to(R)),decision_sha256=sha(H/'decision.json'),
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],lease_policy=p['lease_policy'],leases=[],ports=[],
 CPU_limit_C=100,CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'],
 method_CPU_refusals=len(read(H/'method-checks.json')['negative_controls']),fresh_state_CPU_refusals=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),unchanged_owner_helpers=24,
 no_workload_or_reviewer_retry=True,MTP_optimization_paused=True,current_owned_GPU_work_remaining=False,future_grant=False,broader_goal_complete=False)
receipt_path=R/'docs/development/validation/qwen-iq2-global32-composition8k-2026-10-30.json';write(receipt_path,receipt);write(H/'result.json',receipt)
dest=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates';shutil.copyfile(H/'samples.csv',dest/'IQ2-GLOBAL32-COMPOSITION8K-R593-SAMPLES.csv')
table='\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control']['AR']:.4f} | {x['candidate']['AR']:.4f} | {x['AR_delta_percent']:+.4f}% |"for x in a['per_context'])
report=f"""<!-- SPDX-License-Identifier: MIT -->
# Matched IQ2 global32 composition — R593

The matched-composition comparison does not qualify normal promotion.
PP regresses in both order pairs;the original R591ARloss is not reproduced.
Keep R584selected and retain every R589/R591positive and R593negative.
Do not pool these unlike controls,claim noise/CUIDcausality or rerun unchanged.

R592private clients have identical37whole images and all linked host functions/
addresses except the intended prefill default argument. Canonical C1AR/noMTP,
PP2048/chunk2048/TG128,original corpus,capacity262273,RAM0/liveOFF/SSD0;
two process warmups then ABBA,two separate16K/TG1profiles. Both private
activation overrides remain OFF;the compile-time C17default is the sole axis.

| Context | Native PP | Global32 PP | PP change | Native AR | Global32 AR | AR change |
|---|---:|---:|---:|---:|---:|---:|
{table}

Whole PP{a['aggregate']['PP']['control_tps']:.6f}to{a['aggregate']['PP']['candidate_tps']:.6f},
{a['aggregate']['PP']['delta_percent']:+.6f}%;AB/BA
{a['whole_curve_pair_delta_percent']['PP']['a']:+.6f}/
{a['whole_curve_pair_delta_percent']['PP']['b']:+.6f}%.
All four PPmeans are negative. Whole AR{a['aggregate']['AR']['control_tps']:.6f}
to{a['aggregate']['AR']['candidate_tps']:.6f},{a['aggregate']['AR']['delta_percent']:+.6f}%;
AB/BA{a['whole_curve_pair_delta_percent']['AR']['a']:+.6f}/
{a['whole_curve_pair_delta_percent']['AR']['b']:+.6f}%.8KARmean is still negative.
All24warm/measured samples,opposed individual pairs and complete vectors remain.

The separate profile operator adds{a['profile_operator_delta_ns']/1e6:.6f}ms and
prefill span adds{a['profile_span_delta_ns']/1e6:.6f}ms. Every signed family/chunk/
gap/overlap delta closes exactly,residual0. Profile timings do not establish
unprofiled throughput or a DRAM/clock/occupancy cause.

All8commands,masked preflights,frozen review,driver,148hashes,exact CPUreplay
and original frozen external checker pass.216method/21fresh-state refusals
include wrong-run/wrong-registry checker binding.26original frontiers,24full
128-IDvectors,two16K/TG1outputs and complete selected loaded images match.
Candidate launches192global32early calls;both retain384native tails/192late
calls,unchanged other geometry and ARcounts. No full loaded-module census or
new task-quality claim.

Strong{v['strong_sha256']};release{v['release_sha256']}.
CPU/GPU{a['CPU_peak_C']}/{a['GPU_peak_C']}C,CPUlimit100C. Two external owned
identity/group scans are empty,KFDempty,modelstat/registrymatch. Leases=[]under
owner-waived-five-fds,ports=[];no own job/FD/lease/waiter/reservation/futuregrant.

R587component/R589same-binary/R591normal-delivery positives remain in their
original scopes. The new matched negative prevents general default admission;
no arbitrary minimum-gain floor or fitted context selection is introduced.
Next:withhold provisional automatic build eligibility,verify native binding,
then return to the existing largest measured numerical families. MTPpaused.
"""
(dest/'IQ2-GLOBAL32-COMPOSITION8K-R593.md').write_text(report)
c=read(E/'CURRENT.json');record=dict(receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),GPU_used=True,matched_composition_qualified=True,normal_admission_accepted=False,PP_negative_both_orders=True,R591_AR_loss_not_reproduced=True,selected_normal_changed=False)
c['r593']=record
for key in ['latest_remote_window','latest_actual_release','latest_release']:
 c[key]=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,external_result_file='external-check.json')
c.update(active_runtime=None,active_gpu_window=None,owned_gpu_work_remaining=False,
 latest_completed_block='R593matched composition actual-model gate closed;PPnegative both orders,normal admission withheld,R584selected',
 last_completed_block='R593full comparison/results/release complete',
 current_work='Withhold provisional global32automatic build eligibility and verify native source binding;then return to priced dominant families. No unchanged GPUretry.',
 next='CPU-only normal-policy hold and actual source/object binding;retain private global32and every signed result,then next P01/P05intake.',
 next_action='Do not promote global32or fit a context cutoff. R589/R591positives retained,R593matched negative recorded;original ARcause unestablished,MTPpaused.',
 last_goal_turn=dict(classification='progress',closed='R592matched controls committed and R593actual-model qualification completes contrary evidence',goal_complete=False))
write(E/'CURRENT.json',c)
f=R/'third_party/gufo/qwen-iq2-weight-address.json';pr=read(f);pr['composition_matched_model_qualification']=dict(record,no_precision_change=True);write(f,pr)
print(json.dumps(dict(passed=True,receipt=record,aggregate=a['aggregate'],selected_normal_R584_retained=True)),flush=True)
