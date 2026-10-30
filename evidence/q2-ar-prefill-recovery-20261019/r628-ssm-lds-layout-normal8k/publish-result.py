# SPDX-License-Identifier: MIT
"""Admit verified normal delivery and retain all phase/order counterevidence."""
import csv
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');a=read(H/'analysis.json');v=read(H/'verification.json')
prep=E/'r627-ssm-lds-layout-normal-preparation';build=read(prep/'build-receipt.json')
full=read(R/p['base_acceptance_receipt']);root=H/p['label'];saved=read(root/'independent-review.json')
driver=read(H/'actual-window-driver-result.json');release=read(root/'release.json')
assert v['passed'] and v['external_passed'] and a['passed']
assert driver['actual_child_exit_code']==0 and driver['error'] is None and not driver['timeout']
assert read(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert full['decision']['prefill_candidate_accepted_for_normal_delivery']
assert full['aggregate']['PP']['delta_percent']>0 and all(x>0 for x in full['whole_curve_pair_delta_percent']['PP'].values())
assert a['aggregate']['PP']['delta_percent']>0 and all(x>0 for x in a['whole_curve_pair_delta_percent']['PP'].values())
assert all(point['PP_delta_percent']>0 and point['PP_positive_pairs']==2 for point in a['per_context'])
assert build['qualified_R623_candidate_full_function_and_metadata_exact']
assert build['old25_GPU_full_functions_and_metadata_exact'] and build['other35_complete_GPU_images_exact']
assert build['normal_has_no_private_environment_override'] and build['shared_bench_server_captured_fatbin']
assert build['private_model_entry_wrapper_absent'] and build['common_C17_selector_linked_once']
for pin in [*build['binaries'].values(),*build['archives'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
points_path=D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.csv'
with points_path.open('w',newline='') as f:
    fields=['context','control_PP_tps','candidate_PP_tps','PP_delta_percent','PP_positive_pairs','control_AR_tps','candidate_AR_tps','AR_delta_percent','AR_positive_pairs']
    writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
    for point in a['per_context']:
        row={k:point[k] for k in ('context','PP_delta_percent','PP_positive_pairs','AR_delta_percent','AR_positive_pairs')}
        for phase in ('PP','AR'):
            for arm in ('control','candidate'):row[arm+'_'+phase+'_tps']=point[arm][phase]
        writer.writerow(row)
samples_path=D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-SAMPLES.csv';samples_path.write_bytes((H/'samples.csv').read_bytes())
profile_path=D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-PROFILE.json';profile_path.write_bytes((H/'profile-attribution.json').read_bytes())
next_action='Reprice the actual selected R627prefill profiles by reached role/kernel,then investigate the next largest measured fixed/routed cost;retain R626HCaddress negative,MTPpaused. No unchanged SSM/full256Kretry.'
decision=dict(passed=True,state='NORMAL_PREFILL_DELIVERED',selected_build='build/q2-ssm-lds-layout-normal-r627',
    normal_selected_artifact_changed=True,normal_delivery_GPU_verified=True,
    measured_normal_through=8192,accepted_same_body_model_envelope_through=262144,
    fresh_normal_256K_curve=False,accepted_full256K_receipt=p['base_acceptance_receipt'],
    full256K_PP_delta_percent=full['aggregate']['PP']['delta_percent'],
    normal8K_PP_delta_percent=a['aggregate']['PP']['delta_percent'],
    normal8K_PP_order_pair_delta_percent=a['whole_curve_pair_delta_percent']['PP'],
    normal8K_all8_observed_PP_pairs_positive=True,
    ordinary_AR_dispatch_changed=False,AR_delta_is_noncausal_guard=True,
    quantitative_resource_cause_established=False,minimum_gain_cutoff=None,posthoc_context_cutoff=False,
    normal_runtime_selection_with_private_overrides_OFF=True,
    native_buffer_AR_tail_unsupported_fallbacks_preserved=True,
    supported_regime='Optimized gfx1151;exact2048-row/M16384/K2560/channels10240/taps4;original Q8 buffer span,16B I/Oalignment,checked disjoint spans;other shapes retain existing route.',
    no_new_quantization_or_precision_narrowing=True,
    quality_assessed=False,new_HTTP_qualification=False,MTP_paused=True,
    goal_complete=False,broader_targets_open=True,next=next_action)
(H/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
record=dict(schema='lie.qwen.ssm-lds-layout-normal-delivery.v1',passed=True,actual_GPU_test=True,
    actual_original_model_test=True,actual_normal_model_launch_verified=True,
    label=p['label'],plan_sha256=sha(H/'window-plan.json'),
    aggregate=a['aggregate'],whole_curve_pair_delta_percent=a['whole_curve_pair_delta_percent'],
    per_context=a['per_context'],run_rates=a['run_rates'],decision=decision,
    normal_selected_artifact_changed=True,selected_build=decision['selected_build'],
    all26_input_output_frontiers_verified=True,all24_unprofiled_full128_ID_outputs_verified=True,
    actual_normal_candidate_projection_calls=144,actual_control_projection_calls=144,
    unchanged_boundary_calls_per_profile=144,private_overrides_OFF_both_arms=True,
    complete_loaded_modules_verified=True,other_kernel_geometry_and_AR_counts_unchanged=True,
    exact_saved_CPU_replay=True,artifact_hashes_verified=v['artifact_hashes_verified'],
    excluded_samples=0,warmup_frontiers=8,measured_frontiers=16,profile_frontiers=2,
    original_weight_formats_and_ordered_math_preserved=True,new_precision_narrowing=False,
    profile_operator_delta_ns=a['profile_operator_delta_ns'],profile_kernel_delta_ns=a['profile_kernel_delta_ns'],
    profile_span_delta_ns=a['profile_span_delta_ns'],profile_signed_closure_residual_ns=0,
    profile_timing_is_not_throughput=True,causal_resource_explanation_established=False,
    CPU_peak_C=a['CPU_peak_C'],GPU_peak_C=a['GPU_peak_C'],CPU_limit_C=100,
    actual_driver=driver,actual_commands=read(root/'strong-closure.json')['commands'],
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    external_two_scans_pass=True,external_scans_precede_CPU_replay=True,
    extra_post_replay_scan_claimed=False,
    leases=p['leases'],lease_policy=p['lease_policy'],ports=p['ports'],waived_checks_claimed=False,
    build_receipt_sha256=sha(prep/'build-receipt.json'),binaries=build['binaries'],
    shared_fatbin_sha256=build['shared_fatbin_sha256'],
    source_sha256=p['source_sha256'],source_commit=p['source_commit'],
    performance_files_sha256={str(path.relative_to(R)):sha(path) for path in (points_path,samples_path,profile_path)},
    quality_assessed=False,MTP_paused=True,future_grant=False,owned_GPU_work_remaining=False,goal_complete=False)
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
receipt=R/'docs/development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json'
receipt.write_bytes((H/'result.json').read_bytes())
report=D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md'
lines=['<!-- SPDX-License-Identifier: MIT -->','# R628: normal automatic SSM layout delivery accepted','',
    '**Select the R627 normal bench/server products for qualified gfx1151 prefill.**',
    'R584 remains the saved control and buffer/native fallback;MTP stays paused.',
    'All eight model commands,remote review,148hashes,exact saved CPU replay and',
    'two external scans pass. No private wrapper or environment enablement is needed.','',
    'Original Qwen Q2,shared-core corpus walk,C1 AR/noMTP,PP2048/chunk2048/TG128,',
    '2/4/6/8K,capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto with the existing',
    'temporary-prefix method. Two separate8K/TG1profiles and two full process warmups',
    'precede four unprofiled control/candidate/candidate/control walks.','',
    '| Context | Control PP | Normal PP | PP change | Control AR | Normal AR |',
    '|---:|---:|---:|---:|---:|---:|']
for point in a['per_context']:
    lines.append(f"| {point['context']} | {point['control']['PP']:.6f} | {point['candidate']['PP']:.6f} | {point['PP_delta_percent']:+.6f}% | {point['control']['AR']:.6f} | {point['candidate']['AR']:.6f} |")
pp=a['aggregate']['PP'];ar=a['aggregate']['AR'];pairs=a['whole_curve_pair_delta_percent']
lines+=['',f"Equal-token aggregate PP **{pp['control_tps']:.6f} to {pp['candidate_tps']:.6f} tok/s ({pp['delta_percent']:+.6f}%)**.",
    f"PP order pairs {pairs['PP']['a']:+.6f}/{pairs['PP']['b']:+.6f}%;all eight observed context/order pairs improve.",
    f"AR {ar['control_tps']:.6f} to {ar['candidate_tps']:.6f} tok/s ({ar['delta_percent']:+.6f}%),",
    f"with opposite order signs {pairs['AR']['a']:+.6f}/{pairs['AR']['b']:+.6f}%. Its dispatch is unchanged;no causal decode gain is claimed.",'',
    '| Walk | PP tok/s | AR tok/s |','|---|---:|---:|']
for name,values in a['run_rates'].items():lines.append(f"| {name} | {values['PP']:.6f} | {values['AR']:.6f} |")
lines+=['','[All24warmup/measured samples](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-SAMPLES.csv) remain;',
    'no sample,context or order is dropped and no minimum-gain cutoff is imposed.',
    'Both arms use normal products with both private SSM overrides explicitly OFF.',
    'Actual profiles verify144selected projections and144unchanged boundaries per',
    'arm,full loaded modules,all other reached geometry and ordinary AR counts.',
    'All physical prefixes and full reference ID streams match;this is not Terminal Bench quality.','',
    f"The separate diagnostic target sum changes {a['profile_operator_delta_ns']/1e6:+.6f}ms,whole kernel sum {a['profile_kernel_delta_ns']/1e6:+.6f}ms,",
    f"and span {a['profile_span_delta_ns']/1e6:+.6f}ms. The signed ledger closes with zero residual.",
    '[Every signed diagnostic interval](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-PROFILE.json)',
    'is retained separately from throughput. No physical bank-conflict,DRAM or occupancy cause is established.','',
    'R627 source/build checks preserve the complete accepted numerical function,',
    'all25native numerical functions,35other GPUimages and all unrelated archive',
    'members. Bench/server/captured clients share one C17 owner and fatbin.',
    'The normal delivery is newly measured through8K. The accepted numerical body',
    'has the separate [R623full256Kcomparison](SSM-LDS-COLOUR-MODEL256K-R623.md),',
    'PP+0.641131%with both orders positive. Do not relabel it as a new R627normal256Krun;',
    'its control drift and contrary instrumented pair remain visible.','',
    f"CPU/GPU peaks {a['CPU_peak_C']:.3f}/{a['GPU_peak_C']:.3f}C;CPU limit100C. Driver {driver['elapsed_s']:.3f}s,exit0.",
    f"Strong SHA256`{v['strong_sha256']}`;release SHA256`{v['release_sha256']}`.",
    f"Released`{release['released_at']}`. External scans precede CPU replay;no later scan is claimed.",
    'Leases=[]/ports=[]are owner-waived;no waived check is claimed. No own GPUwork or future grant remains.','',
    next_action,'',
    '[Result/decision receipt](../../../../../development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json).',
    '[148hashes and external closure](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r628-ssm-lds-layout-normal8k/verification.json).',
    '[Exact frozen CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r628-ssm-lds-layout-normal8k/independent-exact-CPU-replay.json).']
report.write_text('\n'.join(lines)+'\n')
current_path=E/'CURRENT.json';current=read(current_path)
assert current['selected_build']=='build/q2-ssm-q8-buffer-normal-r584'
current['previous_selected_normal_build_R584']=current['selected_normal_build']
current['previous_selected_artifacts_R584']=current['selected_artifacts']
selected=dict(build_root=decision['selected_build'],binaries=build['binaries'],hip_fatbin_sha256=build['shared_fatbin_sha256'],
    preparation=p['base_preparation_receipt'],qualification=str(receipt.relative_to(R)),
    delivery_decision=str((H/'decision.json').relative_to(R)),normal_GPU_delivery_measured_through=8192,
    fresh_normal_256K_curve=False,accepted_same_body_model_envelope_through=262144,
    full_256K_envelope_evidence='R623 actual complete same-numerical-body comparison;R627entire candidate function/full metadata exact,not a new normal R627256Krun.',
    ordinary_AR_dispatch_changed=False,all_context_PP_noninferiority_proven=False,
    all_context_AR_noninferiority_proven=False,HTTP_qualification_new=False,MTP_optimization_paused=True,
    root_build_policy=build['source_sha256'])
finished=dict(label=p['label'],plan_sha256=record['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    workload_passed=True,independent_retirement_verified=True,actual_launch_exit=0,external_passed=True,released_at=release['released_at'],status=decision['state'])
current['normal_delivery']=dict(current['normal_delivery_pending'],status='DELIVERED',remaining=None,
    actual_normal_GPU_launch_verified=True,normal_delivery_receipt=str(receipt.relative_to(R)))
current.update(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    selected='R627 normal SSM LDS layout accepted byR628;R584 buffer/native fallback retained;IQ2global32 automatic hold afterR593',
    selected_build=decision['selected_build'],selected_normal_build=selected,
    selected_artifacts=dict(binary=str(R/build['binaries']['bench']['path']),binary_sha256=build['binaries']['bench']['sha256'],
        server_binary=str(R/build['binaries']['server']['path']),server_binary_sha256=build['binaries']['server']['sha256'],
        captured_binary=str(R/build['binaries']['captured']['path']),captured_binary_sha256=build['binaries']['captured']['sha256'],
        hip_fatbin_sha256=build['shared_fatbin_sha256'],normal_qualification=str(receipt.relative_to(R)),
        delivery_decision=str((H/'decision.json').relative_to(R)),reference_for_future_experiments='R627 selected after R628normal8Kacceptance;R584retained. Full256Ksame-body evidence is R623,not a new normalR627curve.'),
    active_gpu_window=None,active_runtime=None,owned_gpu_work_remaining=False,
    latest_release=finished,latest_actual_release=finished,latest_remote_window=finished,
    normal_delivery_pending=None,
    latest_completed_block='R628 actual normal SSM delivery accepted;all26frontiers/24fulloutputs/148hashes/exact replay/two scans pass;selectedR627',
    last_completed_block='R628 normal prefill delivery selected without private wrapper/override',
    current_work='R627normal products selected;reprice next current measured role,keepR626negative and MTPpaused.',
    optimization_status='active_goal;normalR627selected;SSMlayoutdeliveryclosed;MTPpaused',
    next=next_action,next_action=next_action,next_available_safe_action=next_action,
    last_goal_turn_classification='progress: completed actual normal GPU/model delivery and exact replay;accepted small prefill improvement and advanced selected artifactsR584toR627',
    latest_canonical_C1_AR_points=[dict(context=x['context'],PP_tps=x['candidate']['PP'],AR_tps=x['candidate']['AR']) for x in a['per_context']],
    latest_canonical_C1_AR_points_scope=dict(label=p['label'],build=decision['selected_build'],PP=2048,TG=128,chunk=2048,C=1,mode='AR',MTP=False,capacity=262273,cache='RAM0/liveOFF/SSD0',receipt=str(receipt.relative_to(R)),full256K_retained_separately='R623same-body comparison;not measured R627normal256K'),
    r628=dict(status=decision['state'],plan_sha256=record['plan_sha256'],receipt=str(receipt.relative_to(R)),receipt_sha256=sha(receipt),GPU_used=True,selected_normal_artifact_changed=True))
current['current_goal_turn_classification']=current['last_goal_turn_classification']
current['r627'].update(delivery_followup='R628',current_delivery_status='NORMAL_PREFILL_DELIVERED',normal_GPU_delivery_verified_by='R628')
current_path.write_text(json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(passed=True,selected_build=decision['selected_build'],aggregate=a['aggregate'],ordinary_AR_unchanged=True,actual_normal_GPU_delivery_verified=True,owned_GPU_work_remaining=False)))
