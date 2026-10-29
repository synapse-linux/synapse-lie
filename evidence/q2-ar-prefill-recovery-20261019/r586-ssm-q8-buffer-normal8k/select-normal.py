# SPDX-License-Identifier: MIT
"""Select the qualified normal delivery using the retained complete-instance evidence."""
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

p=read(H/'window-plan.json');v=read(H/'verification.json')
result_path=R/'docs/development/validation/qwen-ssm-q8-buffer-normal8k-2026-10-30.json'
result=read(result_path);build_path=R/p['base_preparation_receipt'];build=read(build_path)
full=read(E/'r580-ssm-q8-buffer-model256k/decision.json')
assert result['passed']and read(H/'result-timing-checks.json')['passed']
assert read(H/'independent-exact-CPU-replay.json')['passed']and read(H/v['external_record'])['passed']
assert full['accepted_for_normal_prefill_delivery']and full['model_PP_delta_percent']>0
assert full['ordinary_AR_dispatch_unchanged']and not full['post_hoc_context_fit']
assert build['passed']and build['old24_functions_and_accepted_buffer_full_instructions_metadata_exact']
assert build['normal_has_no_private_environment_override']and build['shared_bench_server_captured_fatbin']
assert build['shared_C17_owner_archives_reused_exact']and build['other35_complete_GPU_images_exact']
for role,artifact in build['binaries'].items():assert sha(R/artifact['path'])==artifact['sha256'],role
assert build['binaries']['captured']['sha256']==p['candidate_binary_sha256']
for name,digest in build['source_sha256'].items():assert sha(R/name)==digest,name
for name,digest in result['published_sha256'].items():assert sha(R/name)==digest,name
checks=read(H/'postcollection-path-correction.json')
assert checks['only_base_scope_label_changed']and not checks['new_GPU_work']and not checks['frozen_checker_changed']
summary=result['summary']['equal_token']
decision=dict(passed=True,state='NORMAL_PREFILL_DELIVERED',normal_selected_artifact_changed=True,
    selected_build='build/q2-ssm-q8-buffer-normal-r584',normal_preparation_receipt=str(build_path.relative_to(R)),
    normal_preparation_receipt_sha256=sha(build_path),normal_delivery_receipt=str(result_path.relative_to(R)),
    normal_delivery_receipt_sha256=sha(result_path),normal_delivery_plan_sha256=result['plan_sha256'],
    accepted_full256K_comparison='R580: exact accepted numerical body;private diagnostic integration',
    full256K_decision_sha256=sha(E/'r580-ssm-q8-buffer-model256k/decision.json'),
    full256K_PP_delta_percent=full['model_PP_delta_percent'],
    full256K_aggregate_pairs=full['aggregate_pairs'],
    normal8K_guard=summary,normal8K_both_negative_PP_cells=[x for x in result['points']if x['PP_positive_pairs']==0],
    normal8K_speedup_established=False,
    decision_basis=[
        'R578complete operator improves0.689177%with original values and full arrays.',
        'R580complete original-model256Kcomparison improves0.132272%with both full-curve pairs positive;every signed cell retained.',
        'R584normal products preserve every accepted numerical instruction/metadata and35other complete images;only shared normal host choice changes.',
        'R586actual automatic selection works with overrideOFF;all full native outputs/images/geometry/closure/replay verify.',
        'Normal8Kguard aggregate+0.016082%has opposing pairs;2K/6Kboth-pair negatives remain visible. It is delivery evidence,not a second independently established speedup.'],
    minimum_gain_cutoff=None,post_hoc_context_fit=False,unchanged_full_curve_retry_required=False,
    all_context_PP_noninferiority_proven=False,all_context_AR_noninferiority_proven=False,
    ordinary_AR_dispatch_unchanged=True,causal_AR_gain_established=False,
    actual_normal_GPU_delivery_measured_through=8192,
    accepted_same_body_model_envelope_through=262144,
    supported_regime='optimized gfx1151;existing C17exact2048-row/M16384/K2560/channels10240/taps4/tile32/alignment gate',
    original_native_AR_tail_unsupported_fallbacks_preserved=True,
    task_quality_assessed=False,HTTP_qualification_new=False,MTP_optimization_paused=True,
    original_formats_and_arithmetic_preserved=True,new_precision_narrowing=False,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    initial_collector_exit1_retained=True,external_scope_path_only_corrected=True,
    independent_frozen_review_unchanged=True,leases=[],lease_policy=p['lease_policy'],future_grant=False,
    broader_targets_open=True,next='R583original-IQ2 raw-byte/alignment and complete same-feature mixed-route GPUqualification;no new model timing before numeric/graph/image gate.')
put(H/'decision.json',decision)
out=R/'docs/development/validation/qwen-ssm-q8-buffer-normal-delivery-2026-10-30.json'
put(out,decision)
report=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-BUFFER-NORMAL-DELIVERY-R586.md'
with report.open('x')as f:f.write('''<!-- SPDX-License-Identifier: MIT -->
# Automatic original-Q8 SSM delivery decision — R586

Select the prepared normal R584 bench/server/captured products for their qualified
optimized gfx1151 prefill envelope. Existing C17 exact-shape/alignment checks,
native ordinary AR/tails/unsupported fallbacks remain. No user option or private
environment override is needed;no new quantization or precision narrowing.

The accepted complete R580 comparison through256K gives+0.132272%equal-token PP,
with both aggregate pairs positive. Keep this small benefit without a gain floor
or a fitted context interval. R584preserves the accepted numerical instructions/
metadata and35other complete GPUimages;only the normal host choice changes.

R586verifies actual automatic execution with both private overridesOFF,complete
loaded images,all26input/output frontiers and24full128-ID unprofiled vectors.
Its2K..8K equal-token PPguard is+0.016082%,with pairs-0.124048/+0.156277%.
2K loses0.078912%and6K loses0.127441%,both pairs negative;4K/8Kmeans improve.
These cells are retained. This guard is not an independently established8K
speedup or proof of all-context noninferiority. Ordinary ARdispatch is unchanged;
its observed+0.042468%is not a causal decode gain. MTP remains paused.

Normal delivery itself is measured through8K. The complete256Kmeasurement uses
the same accepted numerical body in R579/R580;do not relabel it as a new normal
R584256Krun. No new HTTP,task-quality,physical-bandwidth or occupancy claim.

The workload,review,148hashes,exact CPUreplay and two external scans pass.
The first postcollection verifier used the withdrawnR585path and exited1;
all original bytes/error remain. A separately retained read-only checker changes
only that scope path and passes the same complete retirement conditions.
No GPU rerun or frozen reviewer modification was used to correct collection.

Next:qualify the prepared original-IQ2 address readers on complete raw/alignment,
mixed numerical,actual graph and loaded-image contracts before model integration.
[All normal-delivery timings](SSM-Q8-BUFFER-NORMAL8K-R586.md).
''')
current_path=E/'CURRENT.json';c=read(current_path)
assert c['selected_build']=='build/q2-hc-moe-normal-candidate-r509'
c['previous_selected_normal_build_R509']=c['selected_normal_build']
c['previous_selected_artifacts_R509']=c['selected_artifacts']
selected=dict(build_root=decision['selected_build'],binaries=build['binaries'],
    hip_fatbin_sha256=build['shared_fatbin_sha256'],
    preparation=str(build_path.relative_to(R)),qualification=str(result_path.relative_to(R)),
    delivery_decision=str(out.relative_to(R)),normal_GPU_delivery_measured_through=8192,
    fresh_normal_256K_curve=False,accepted_same_body_model_envelope_through=262144,
    full_256K_envelope_evidence='R580 actual complete model comparison;exact R578/R579/R584numerical body/fullmetadata;not a new normalR584256Krun',
    ordinary_AR_dispatch_changed=False,unprofiled_AR_noninferiority_proven=False,
    all_cell_PP_noninferiority_proven=False,HTTP_qualification_new=False,
    MTP_optimization_paused=True,root_build_policy=build['source_sha256'])
finished=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,
    actual_launch_exit=0,external_passed=True,status=decision['state'])
c.update(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    active_gpu_window=None,active_runtime=None,owned_gpu_work_remaining=False,
    latest_release=finished,latest_actual_release=finished,latest_remote_window=finished,
    selected_build=decision['selected_build'],selected_normal_build=selected,
    selected_artifacts=dict(binary=str(R/build['binaries']['bench']['path']),binary_sha256=build['binaries']['bench']['sha256'],
        server_binary=str(R/build['binaries']['server']['path']),server_binary_sha256=build['binaries']['server']['sha256'],
        captured_binary=str(R/build['binaries']['captured']['path']),captured_binary_sha256=build['binaries']['captured']['sha256'],
        hip_fatbin_sha256=build['shared_fatbin_sha256'],normal_qualification=str(result_path.relative_to(R)),
        delivery_decision=str(out.relative_to(R)),
        reference_for_future_experiments='R584automatic normal selected after R586 canonical PP2048/chunk2048/TG1288Kdelivery;R509retained historicalcontrol. R580full256Ksame-body evidence remains separate;no all-cell noninferiority claim.'),
    latest_completed_block='R586automatic normal SSM delivery qualified/selected;all outputs/images/148hashes/exact replay/two scans pass',
    last_completed_block='R586automatic normal SSM prefill delivery selected',
    current_work='R584normal products selected after R586;R583IQ2 complete GPUqualification is next,not yet admitted.',
    optimization_status='active_goal;normalR584selected;SSMdelivery closed;MTPpaused',
    next='Prepare/freeze original-IQ2 R583raw and complete same-feature mixed-route GPUqualification over exact objects;fresh R586release gates required.',
    next_action='R583GPU numerics/raw/graph/loaded images before performance or model selection. No unchangedSSM/full256Kretry.',
    next_available_safe_action='CPU-only R583window method qualification against actual current selectedR584and R586closure;no new frozen GPUwindow yet.',
    current_goal_turn_classification='progress: R586actual automatic normal product delivery and retirement accepted;selected artifact advancedR509toR584',
    last_goal_turn_classification='progress: R586normal SSMdelivery selected;all signed guard samples retained',
    latest_canonical_C1_AR_points=[dict(context=x['context'],PP_tps=x['ON_PP_tps'],AR_tps=x['ON_AR_tps'])for x in result['points']],
    latest_canonical_C1_AR_points_scope=dict(label=p['label'],build=decision['selected_build'],
        PP=2048,TG=128,chunk=2048,C=1,mode='AR',MTP=False,capacity=262273,cache='RAM0/liveOFF/SSD0',
        receipt=str(result_path.relative_to(R)),full256K_retained_separately='R580;not measuredR584normal256K'))
c['r586']=dict(status=decision['state'],receipt=str(result_path.relative_to(R)),sha256=sha(result_path),
    decision=str(out.relative_to(R)),decision_sha256=sha(out),GPU_used=True,selected_normal_artifact_changed=True)
current_path.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,selected_build=decision['selected_build'],decision=str(out.relative_to(R)),
    ordinary_AR_unchanged=True,all_context_noninferiority_proven=False,owned_GPU_work_remaining=False)))
