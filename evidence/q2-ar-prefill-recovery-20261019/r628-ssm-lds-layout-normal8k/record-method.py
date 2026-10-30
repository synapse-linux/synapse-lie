# SPDX-License-Identifier: MIT
"""Record frozen method and actual admission separately from final acceptance."""
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=sha(H/'window-plan.json')
assert want==(H/'window-plan.sha256').read_text().strip()
checks=read(H/'method-checks.json');fresh=read(H/'freeze-checks.json')
assert checks['passed'] and fresh['passed'] and fresh['actual_local_predecessor_closure_verified']
assert len(checks['negative_controls'])==208 and len(fresh['invalid_fresh_states_rejected'])==21
assert checks['actual_nonzero_child_exit_preserved'] and checks['declared_review_deadline_enforced']
for name,want_source in p['analysis_source_sha256'].items():assert sha(R/name)==want_source,name
for name,want_source in p['source_sha256'].items():assert sha(R/name)==want_source,name
observations=sorted(H.glob('observation-*.json'));observed=read(observations[-1])
assert observed['actual_exit_code']==0
state=json.loads(observed['stdout']);admission=state['admission']
assert admission and admission['plan_sha256']==want and state['release'] is None
record=dict(schema='lie.qwen.ssm-lds-layout-normal8k-method.v1',passed=True,
    label=p['label'],plan_sha256=want,method_preparation_GPU_used=False,
    actual_GPU_admission_observed=True,actual_admission=admission,
    normal_runtime_acceptance_pending=True,normal_selected_artifact_changed=False,
    reference_control='R584 saved selected normal client',candidate='R627 canonical normal client',
    private_SSM_overrides_OFF_in_both=True,distinct_executables=True,
    qualification='Original model,shared C17 core;all physical prefixes/full128-IDoutputs,actual whole loaded modules and actual selected-kernel geometry/counts required.',
    numerical_function_and_other_native_functions_unchanged=True,
    complete_model_overhead_charged=True,
    canonical=dict(C=1,mode='AR',MTP=False,PP=2048,chunk=2048,TG=128,
        contexts=[2048,4096,6144,8192],capacity=262273,RAM_cache_bytes=0,live_cache=False,SSD_cache_bytes=0),
    diagnostic_profiles=dict(cases=2,context=8192,TG=1,performance_assessed=False,
        expected_selected_projections_per_profile=144,expected_boundaries_per_profile=144),
    process_warmup_walks=2,measured_order=['control-a','candidate-a','candidate-b','control-b'],
    negative_method_controls=208,invalid_fresh_states_rejected=21,
    unchanged_keeper_functions=24,declared_review_bound_seconds=p['review_seconds'],
    whole_seconds=p['whole_seconds'],case_seconds=p['case_seconds'],CPU_limit_C=p['cpu_limit_mc']/1000,
    leases=p['leases'],lease_policy=p['lease_policy'],ports=p['ports'],waived_checks_claimed=False,
    full256K_comparison_reused_from=p['full256K_comparison_reused_from'],
    predecessor=p['predecessor'],local_freezer_schema_adjustment_before_SSH_retained=True,
    future_grant=False,goal_complete=False)
(H/'method-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
dest=R/'docs/development/validation/qwen-ssm-lds-layout-normal8k-method-r628-2026-10-30.json'
dest.write_bytes((H/'method-receipt.json').read_bytes())
current_path=H.parent/'CURRENT.json';current=read(current_path)
assert current['latest_release']['label']==p['predecessor']['label']
current.update(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    latest_completed_block='R628 normal-delivery method frozen;208rejecting controls/21fresh-state refusals;actual original-model scope admitted',
    next='Observe the same R628run through eight bounded model commands,review,owned closure/release;collect and exactly replay before deciding normal delivery acceptance.',
    next_action='Same R628only;no duplicate admission or unchanged256Krerun. R584 remains selected until normal acceptance.',
    next_available_safe_action='Poll the confirmed live R628driver/remote supervisor and prepare result publication locally.',
    owned_gpu_work_remaining=True,
    active_gpu_window=dict(label=p['label'],plan_sha256=want,status='ADMITTED',admission=admission,
        local_tool_session=98256,local_launcher_pid=2894840,local_launcher_start_ticks=40903922),
    active_runtime=dict(label=p['label'],supervisor_pid=admission['supervisor_pid'],supervisor_start_ticks=admission['supervisor_start_ticks'],phase=state['current_case']),
    last_goal_turn_classification='progress: froze and admitted one actual normal automatic-delivery benchmark after80source tests,208method controls,21fresh-state refusals and live checks',
    r628=dict(status='ADMITTED_NORMAL_DELIVERY_8K',plan_sha256=want,
        method_receipt=str(dest.relative_to(R)),method_receipt_sha256=sha(dest),normal_selected_artifact_changed=False))
current_path.write_text(json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_admission=admission,normal_runtime_acceptance_pending=True)))
