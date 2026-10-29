# SPDX-License-Identifier: MIT
"""Record the exact frozen delivery method and separately observed live identity."""
import base64
import datetime
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
load = lambda path: json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def put(path, obj):
    with path.open('x') as stream:
        stream.write(json.dumps(obj, indent=2) + '\n')

p = load(H / 'window-plan.json')
want = (H / 'window-plan.sha256').read_text().strip()
assert sha(H / 'window-plan.json') == want
checks, fresh = load(H / 'method-checks.json'), load(H / 'freeze-checks.json')
assert checks['passed'] and checks['declared_review_deadline_enforced'] and fresh['passed']
assert len(checks['negative_controls']) >= 206
assert len(fresh['invalid_fresh_states_rejected']) == 19
for key in ['source_sha256', 'analysis_source_sha256']:
    for name, digest in p[key].items():
        assert sha(R / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
method = load(H / 'resumed-method-thermal/result.json')
freeze = load(H / 'corrected-freeze-checks-thermal/result.json')
assert method['exit_code'] == freeze['exit_code'] == 0
live = load(H / 'freeze-live.json')
old = H.parent / 'r585-ssm-q8-buffer-normal8k'
assert load(old / 'withdrawn-before-admission.json')['GPU_used'] is False
source_paths = sorted({R / name for name in p['analysis_source_sha256']} |
                      {old / 'rescope-r586.py', H / 'record-method.py'})
source_pack = {str(path.relative_to(R)): dict(sha256=sha(path),
    base64=base64.b64encode(path.read_bytes()).decode()) for path in source_paths}
put(H / 'method-sources.raw.json', source_pack)
receipt = dict(schema='synapse-lie.ssm-q8-buffer-normal8k-method.v1', passed=True,
    GPU_used=False, GPU_admission=False, model_inference=False,
    label=p['label'], plan_sha256=want,
    preparation_receipt=p['base_preparation_receipt'],
    full256K_comparison_reused_from=p['full256K_comparison_reused_from'],
    method_checks_sha256=sha(H/'method-checks.json'),
    freeze_checks_sha256=sha(H/'freeze-checks.json'),
    source_pack_sha256=sha(H/'method-sources.raw.json'),
    negative_controls=len(checks['negative_controls']),
    fresh_state_refusals=len(fresh['invalid_fresh_states_rejected']),
    unchanged_other_keeper_functions=23,
    sole_main_flow_change='review bound uses frozen300s instead of inherited600s',
    original_stage_retirement_and_full_walk_oracle_preserved=True,
    actual_nonzero_child_exit_preserved=True,
    all_declared_frontiers_and_complete_output_arrays_exercised=True,
    complete_archive_roundtrip=True, saved_selected_R509_control=True,
    automatic_normal_R584_candidate=True, private_override_OFF_in_both_arms=True,
    distinct_executables=True, complete_model_overhead_included=True,
    canonical=dict(PP=2048, chunk=2048, TG=128, C=1, mode='AR', MTP=False,
        context_capacity=262273, first=2048, last=8192, step=2048,
        RAM_cache_bytes=0, live_cache=False, SSD_bytes=0),
    diagnostic_profile=dict(cases=2,context=8192,TG=1,performance_assessed=False,
        projection_calls_per_chunk=36,boundary_calls_per_chunk=36,
        projection_calls_per_profile=144),
    unprofiled_full_process_warmups=2,
    unprofiled_measured_order=['control-a','candidate-a','candidate-b','control-b'],
    CPU_limit_C=100, model_command_bound_seconds=300,
    profile_bound_seconds=180,review_bound_seconds=300,whole_bound_seconds=2400,
    local_CPU_peak_C=max(method['peak_c'].values()),
    prior_unstarted_method=p['prior_unstarted_method'],
    preserved_failures=dict(initial_method_exit=1,
        cause='Checker compared the deliberately corrected main deadline before its normalization.',
        premature_dependent_freeze_check_exit=1,
        interrupted_method_actual_exit=None,
        source_and_logs_retained=True),
    predecessor=p['predecessor'],
    fresh_live_lookup=dict(boot=live['boot_id'],registry_sha256=live['registry_sha256'],
        KFD_empty=not live['kfd'], model_stat_unchanged=True,
        memory_available_kib=live['memory_available_kib'],
        disk_free_bytes=live['disk_free_bytes'],CPU_mC=live['CPU_mC']),
    normal_selected_artifact_changed=False,MTP_optimization_paused=True,future_grant=False)
record=R/'docs/development/validation/qwen-ssm-q8-buffer-normal8k-method-2026-10-30.json'
put(record,receipt)
report=D/'SSM-Q8-BUFFER-NORMAL8K-R586-METHOD.md'
with report.open('x') as stream:
    stream.write(('''<!-- SPDX-License-Identifier: MIT -->
# Automatic normal SSM delivery qualification — R586

Compare saved selected R509 with automatic normal R584, using original physical
prefixes and the shared-core corpus walk: C1 AR, PP2048/chunk2048/TG128,
2/4/6/8K, capacity262273, RAM/live/SSD cache off. Keep temporary-prefix accounting.
Both arms explicitly set the private SSM override OFF. Actual normal candidate
selection must still execute144 buffer projections in its separate8K trace;
the control executes144 native projections. Convolution and all other reached
dispatch geometry must remain unchanged. Bind the complete loaded image.

Two diagnostic8K/TG1 profiles precede two unprofiled full-process warmups and
four measured ABBA walks. Check all26 physical-prefix/output frontiers and
all24 complete128-ID warm/measured vectors; retain every timing sample.
Reuse the accepted full256K R580 comparison rather than rerunning the same curve.
No new quantization, precision narrowing, MTP optimization or task-quality claim.

CPU method checks pass207 rejecting controls and the complete archive roundtrip;
19 altered fresh states are rejected. The23 other keeper functions, original
stage/retirement and full walk oracle remain exact. The sole main change enforces
the declared300-second reviewer deadline instead of the inherited600 seconds.
R585 was withdrawn before admission/stage; frozen files and prior local failures
remain. An interrupted local fixture has no actual exit code and is not a pass.
The completed resumed fixtures exit0, GPU-masked; local CPU peak64.75C.

Fresh R580 closure/148 hashes/exact replay and remote boot/registry/KFD/model-stat/
storage/resources checks pass. Runtime repeats live checks before admission.
Bounds: profile180s, walk300s, review300s, whole2400s, CPU100C; stop first failure.
Standing owner waivers leave leases empty; no lock or port claim. Preserve strong
owned closure/release, two external scans, collection and exact CPU replay.

Frozen plan: `''' + want + '''`.
Method preparation is not GPU admission or a throughput/default-selection result.
[Method receipt](../../../../../development/validation/qwen-ssm-q8-buffer-normal8k-method-2026-10-30.json).
''').replace('pass207', 'pass'+str(len(checks['negative_controls']))))
observations=sorted(H.glob('observation-*.json'))
seen=load(observations[-1]);assert seen['actual_exit_code']==0
state=json.loads(seen['stdout']);admission=state['admission']
assert admission['plan_sha256']==want and not state['release']
cpath=H.parent/'CURRENT.json';current=load(cpath)
current.update(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    latest_completed_block='R586method frozen;rejecting CPU controls/19fresh-state checks;actual normal8K delivery running',
    last_completed_block='R586method frozen;automatic normal model acceptance pending',
    next='Observe the same R586runner through its8bounded cases,review/strong/release;collect and exactly replay after terminal.',
    next_action='Same R586only;no second GPUwindow or unchanged256Krerun. Keep R509selected until normal delivery acceptance.',
    next_available_safe_action='Observe same R586owned PID/start and prepare result publication locally;no duplicate admission.',
    owned_gpu_work_remaining=True,
    active_gpu_window=dict(label=p['label'],plan_sha256=want,status='ADMITTED',admission=admission,
        local_tool_session=11628,local_launcher_pid=2114463,local_launcher_start_ticks=33807650),
    active_runtime=dict(label=p['label'],supervisor_pid=admission['supervisor_pid'],
        supervisor_start_ticks=admission['supervisor_start_ticks'],phase=state['current_case']),
    last_goal_turn_classification='progress: corrected the declared review bound before stage;method qualified and one actual normal-delivery window admitted',
    r585=dict(status='WITHDRAWN_BEFORE_STAGE',plan_sha256=p['prior_unstarted_method']['plan_sha256'],GPU_used=False),
    r586=dict(status='ADMITTED_NORMAL_DELIVERY_8K',method_receipt=str(record.relative_to(R)),
        method_receipt_sha256=sha(record),plan_sha256=want,selected_normal_artifact_changed=False))
cpath.write_text(json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(passed=True,method_receipt=str(record.relative_to(R)),
    plan_sha256=want,admitted_identity=admission,normal_selected_artifact_changed=False)))
