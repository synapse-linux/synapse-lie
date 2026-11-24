# SPDX-License-Identifier: MIT
"""Record the frozen whole-model milestone without claiming GPU admission."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');m=read(H/'method-checks.json');f=read(H/'freeze-checks.json');live=read(H/'freeze-live.json')
assert len(m['negative_controls'])==204 and len(m['unchanged_owned_helpers'])==24
assert m['passed']and f['passed']and m['actual_nonzero_child_exit_preserved']
assert len(f['invalid_fresh_states_rejected'])==19
assert p['control_is_saved_selected_R509']and not p['same_binary']and not p['same_executable_path']
assert p['leases']==[]and p['lease_policy']=='owner-waived-five-fds'
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
for n,d in p['analysis_source_sha256'].items():assert sha(R/n)==d,n
assert read(H/'corrected-method-thermal/result.json')['exit_code']==read(H/'freeze-check-thermal/result.json')['exit_code']==0
assert live['tail']['label']==p['predecessor']['label']and not live['kfd']
logs=[*H.glob('*-thermal/command.log')]
(H/'logs.raw.json').write_text(json.dumps({str(n.relative_to(H)):dict(encoding='base64',sha256=sha(n),data=base64.b64encode(n.read_bytes()).decode())for n in logs},indent=2)+'\n')
record=dict(schema='synapse-lie.ssm-q8-buffer-model256k-method.v1',passed=True,GPU_used=False,
    GPU_admission=False,model_inference=False,remote_read_only_freeze=True,
    label=p['label'],plan_sha256=sha(H/'window-plan.json'),method_checks_sha256=sha(H/'method-checks.json'),
    freeze_checks_sha256=sha(H/'freeze-checks.json'),negative_controls=204,fresh_state_refusals=19,
    unchanged_owner_helpers=24,unchanged_main_stage_retirement=True,
    actual_nonzero_child_exit_preserved=True,all128frontiers_and_complete_output_arrays_exercised=True,
    unchanged_original_walk_oracle=True,complete_archive_roundtrip=True,
    saved_selected_R509_control=True,distinct_executables=True,complete_model_overhead_included=True,
    canonical=dict(PP=2048,chunk=2048,TG=128,C=1,mode='AR',MTP=False,
      context_capacity=262273,first=2048,last=262144,step=2048,RAM_cache_bytes=0,live_cache=False,SSD_bytes=0),
    diagnostic_profile=dict(cases=2,context=262144,TG=1,performance_assessed=False,
      projection_calls_per_chunk=36,boundary_calls_per_chunk=36,projection_calls_per_profile=4608),
    unprofiled_full_process_warmups=2,unprofiled_measured_order=['control-a','candidate-a','candidate-b','control-b'],
    CPU_limit_C=100,model_command_bound_seconds=1500,profile_bound_seconds=900,whole_bound_seconds=12000,
    local_CPU_peak_C=max(v for name in ['preparation-thermal','binding-thermal','method-thermal','corrected-method-thermal','freeze-check-thermal']for k,v in read(H/name/'result.json')['peak_c'].items()if 'hwmon6/'in k),
    preserved_initial_local_method_exit=1,initial_failure='Raw build-info stdout bound instead of decoded JSON identity; unfrozen plan corrected; no model/GPU work occurred.',
    predecessor=p['predecessor'],fresh_live_lookup=dict(boot=live['boot_id'],registry_sha256=live['registry_sha256'],KFD_empty=True,model_stat_unchanged=True,memory_available_kib=live['memory_available_kib'],disk_free_bytes=live['disk_free_bytes'],CPU_mC=live['CPU_mC']),
    same_qualified_R578_numerical_body=True,original_formats_preserved=True,new_precision_narrowing=False,
    normal_default_changed=False,MTP_optimization_paused=True,future_grant=False,
    next='One bounded fresh live-admission attempt for this exact plan, then actual loaded-module/SSM dispatch verification, full warmups and ABBA, collection/replay/strong/release/two external owned retirement scans.')
receipt=R/'docs/development/validation/qwen-ssm-q8-buffer-model256k-method-2026-10-29.json'
receipt.write_text(json.dumps(record,indent=2)+'\n');(H/'method-status.json').write_text(json.dumps(record,indent=2)+'\n')
c=H.parent/'CURRENT.json';state=read(c)
state.update(current_work='R580 full256K saved selected R509 versus R579 SSM buffer model method frozen; GPU admission pending',
    current_goal_turn_classification='progress: R579 committed; distinct-reference R580 complete method and live predecessor/state gates qualified; no new model-rate result',
    next=record['next'],next_action=record['next'],next_available_safe_action=record['next'],
    r580=dict(status='FROZEN_METHOD_ONLY_NOT_ADMITTED',plan_sha256=record['plan_sha256'],receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=False))
c.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_started=False,plan_sha256=record['plan_sha256'],receipt_sha256=sha(receipt),CPU_peak_C=record['local_CPU_peak_C'])))
