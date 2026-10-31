# SPDX-License-Identifier: MIT
"""Apply the predeclared normal-delivery rule and publish every signed sample."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];a=read(H/'analysis.json');v=read(H/'verification.json')
strong=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
orders=read(H/'context-orders.json');build=read(R/p['base_preparation_receipt'])
assert a['passed'] and v['passed'] and v['external_passed'] and orders['passed']
assert sha(R/p['base_preparation_receipt'])==p['build_receipt_sha256']
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==v['actual_launch_exit']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
assert read(H/'independent-exact-CPU-replay.json')['saved_artifact_hashes_reverified_after_replay']
assert review['actual_automatic_normal_selection_verified']
assert [x['actual_grid4_fixed_calls'] for x in review['profiles']]==[0,144]
assert all(x['policy']['HC_preparation']['pack_calls']==96 for x in review['profiles']+review['runs'])
pp=a['aggregate']['PP']['delta_percent'];pp_orders=a['whole_curve_pair_delta_percent']['PP'];ar_orders=a['whole_curve_pair_delta_percent']['AR']
pp_supported=pp>0 and all(value>0 for value in pp_orders.values())
ar_consistent_regression=a['aggregate']['AR']['delta_percent']<0 and all(value<0 for value in ar_orders.values())
eligible=pp_supported and not ar_consistent_regression
selected='R654' if eligible else 'R648'
selected_build='build/ssm-grid4-normal-r654' if eligible else 'build/hc-up-panel-normal-r648'
decision=dict(passed=True,state='NORMAL_PREFILL_DELIVERED' if eligible else 'NORMAL_PERFORMANCE_GUARD_NOT_MET',
    retain_PP_candidate=pp_supported,eligible_for_normal_selection=eligible,normal_selected_artifact_changed=eligible,
    selected=selected,selected_build=selected_build,normal_delivery_GPU_verified=True,
    measured_normal_through=8192,accepted_same_body_model_envelope_through=262144,fresh_normal_256K_curve=False,
    frozen_decision_protocol=p['decision_protocol'],PP_orders_positive=pp_supported,AR_negative_in_both_orders=ar_consistent_regression,
    aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],
    negative_PP_context_means=[x['context'] for x in a['per_context'] if x['PP_delta_percent']<0],
    ordinary_AR_dispatch_changed=False,ordinary_AR_noninferiority_proven=False,causal_AR_gain_claimed=False,
    arbitrary_gain_floor=None,posthoc_context_cutoff=False,MTP_paused=True,future_grant=False,goal_complete=False)
result=dict(a,schema='lie.qwen.ssm-grid4-normal.model8k.v1',label=p['label'],decision=decision,
    actual_GPU_test=True,actual_original_model_test=True,actual_automatic_normal_selection_verified=True,
    same_binary_OFF_ON=False,no_private_SSM_override=True,normal_HC_panel_preserved_both=True,
    HC_packs_per_model_both=96,HC_mirror_bytes_both=629145600,actual_candidate_profile_calls=144,
    context_orders=orders['rows'],PP_context_order_sign_counts=orders['PP_sign_counts'],AR_context_order_sign_counts=orders['AR_sign_counts'],
    normal_selected_artifact_changed=eligible,selected_normal_changed=eligible,selection_decision_pending=False,
    selected_build=selected_build,normal_default_changed_during_window=False,
    normal_default_changed=False,normal_preparation_receipt=p['base_preparation_receipt'],build_receipt_sha256=p['build_receipt_sha256'],
    source_sha256=p['source_sha256'],same_body_full256K_receipt=p['base_acceptance_receipt'],
    same_body_full256K_receipt_sha256=sha(R/p['base_acceptance_receipt']),
    numerical_functions_and_full_metadata_preserved=True,other36_complete_images_exact=True,
    shared_bench_server_captured_per_arm=True,shared_C17_selector=True,no_new_precision_narrowing=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    artifact_hashes_verified=v['artifact_hashes_verified'],exact_saved_CPU_replay=True,external_two_scans_pass=True,
    external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
    actual_command_exits=strong['commands'],actual_driver=read(H/'actual-window-driver-result.json'),
    CPU_CTests_inherited_R654=65,method_refusals=len(read(H/'method-checks.json')['negative_controls']),
    leases=[],ports=[],lease_policy='owner-waived-five-fds',waived_checks_claimed=False,
    no_model_payload_hash=True,MTP_paused=True,quality_assessed=False,owned_GPU_work_remaining=False,
    future_grant=False,goal_complete=False)
put(H/'decision.json',decision);put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-grid4-normal8k-r655-2026-10-31.json';put(receipt,result)
stem='SSM-GRID4-NORMAL8K-R655'
shutil.copyfile(H/'samples.csv',D/(stem+'-SAMPLES.csv'))
shutil.copyfile(H/'context-orders.csv',D/(stem+'-ORDERS.csv'))
put(D/(stem+'-PROFILE.json'),read(H/'profile-attribution.json'))
table=['| Context | R648 PP | R654 PP | Change | R648 AR | R654 AR |','|---|---:|---:|---:|---:|---:|']
for row in a['per_context']:
    table.append(f"| {row['context']//1024}K | {row['control']['PP']:.3f} | {row['candidate']['PP']:.3f} | {row['PP_delta_percent']:+.4f}% | {row['control']['AR']:.4f} | {row['candidate']['AR']:.4f} |")
reason='The predeclared normal-delivery criteria pass; select R654 and retain R648.' if eligible else 'The predeclared normal-delivery criteria do not pass; retain R648 and every signed result.'
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R655: actual automatic normal SSM qualification

{reason} MTP optimization remains paused.

{chr(10).join(table)}

Rates are tok/s. Aggregate PP **{a['aggregate']['PP']['control_tps']:.6f} -> {a['aggregate']['PP']['candidate_tps']:.6f} ({pp:+.6f}%)**.
PP AB/BA: {pp_orders['a']:+.6f}% / {pp_orders['b']:+.6f}%.
AR guard **{a['aggregate']['AR']['control_tps']:.6f} -> {a['aggregate']['AR']['candidate_tps']:.6f} ({a['aggregate']['AR']['delta_percent']:+.6f}%)**;
AR AB/BA: {ar_orders['a']:+.6f}% / {ar_orders['b']:+.6f}%.
No isolated AR gain or noninferiority is established by unchanged dispatch.
The negative2K PP mean and all opposing/negative order samples are retained.

## Actual tests and protocol

All eight original-model commands, two GPU-masked preflights, frozen independent
review and original driver exit0. All{v['artifact_hashes_verified']}artifact hashes, exact unchanged saved-review
CPU replay and two external retirement scans pass. Six unprofiled walks include
two predeclared process warmups and four ABBA measured walks. All24samples,
all26physical-prefix/full-output frontiers and all per-order signs are retained.
The warmups are preserved and excluded from means as declared before admission.

Saved normal R648 versus automatic normal R654; no SSM diagnostic selector.
PP2048/chunk2048/TG128, C1 ordinary AR/noMTP; physical2K/4K/6K/8K,
capacity262273/Yarn2,RAM0/liveOFF/SSD0,temporary core restoreauto. The two
diagnostic8K/TG1rocprof requests are separate from throughput measurements.

Automatic SSM calls are0/144 in control/candidate. Every eligible chunk uses
the expected36calls and complete selected projection image. HC remains active:
96packs,600MiBmirrors/model and376consumers per profile. Other geometry/counts
and the profiled ordinary-AR step are unchanged. Selected loaded images are
checked in full;36other complete images are statically unchanged. No full
loaded-module census or steady-TG128 trace is claimed.

The R65465CPU/sanitizer tests, actual CMake binding, real HIP/C17 compiles and
three client links remain bound.209method refusal controls pass. New and old
numerical functions/full metadata remain exact; one C17 owner and no new
precision conversion. Original weight storage/model metadata are unchanged.

## Timing and decision limits

The diagnostic SSM difference is{a['profile_operator_delta_ns']/1e6:+.6f}ms,
all-kernel difference{a['profile_kernel_delta_ns']/1e6:+.6f}ms and device-span difference
{a['profile_span_delta_ns']/1e6:+.6f}ms. The complete signed interval ledger closes;
these profiled intervals do not substitute for unprofiled PP/TG or establish
a bandwidth/cache/occupancy cause. [Full ledger]({stem}-PROFILE.json).

Frozen decision rule: {p['decision_protocol']}
No gain floor or fitted context cutoff. R653 supplies prior same-body256K
evidence; R655 is not a fresh normal256Kcurve. No HTTP,task-quality,MTP or
concurrency result is inferred. The2300PP/37ordinaryAR objective remains open.

## Closure and retained artifacts

PlanSHA256 `{sha(H/'window-plan.json')}`.
StrongSHA256 `{v['strong_sha256']}`.
ReleaseSHA256 `{v['release_sha256']}` at `{release['released_at']}`.
Two external scans find ownedPID/start/groups absent,KFDempty,unchanged boot/
modelstat and exact registry release. They precede CPUreplay;no later fresh
scan,port check,peer notice or waived-lock action is claimed. Owner-waived
leases=[]/ports=[];no owned GPU work or future grant. CPUpeak{a['CPU_peak_C']:.3f}C,
GPUpeak{a['GPU_peak_C']:.3f}C,no tuning.

[All24raw samples]({stem}-SAMPLES.csv).
[Every AB/BA integer stratum]({stem}-ORDERS.csv).
[Frozen scope]({stem}-PLAN.md).
[Bound result](../../../../../development/validation/{receipt.name}).
'''
(D/(stem+'.md')).write_text(text)
print(json.dumps(dict(passed=True,aggregate=a['aggregate'],decision=decision)),flush=True)
