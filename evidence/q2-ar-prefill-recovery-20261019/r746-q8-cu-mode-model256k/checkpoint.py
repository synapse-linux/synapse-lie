# SPDX-License-Identifier: MIT
"""Record a verified live checkpoint; preserve the last completed measurements."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
observed_path=sorted(H.glob('observation-*.json'))[-1]
observation=read(observed_path)
assert observation['actual_exit_code']==0 and observation['read_only']
live=observation['observed']
assert live['supervisor_identity_matches'] and not live['release_exists']
assert live['admission']['plan_sha256']==sha(H/'window-plan.json')
assert live['admission']['preflight_exits']=={'qwen-control':0,'qwen-candidate':0}
pid=1216386
local_stat=Path('/proc')/str(pid)/'stat'
assert int(local_stat.read_text().rsplit(') ',1)[1].split()[19])==12336360
assert not (H/'actual-window-driver-result.json').exists()
checkpoint=dict(passed=True,scope='Live admission and preparation only; full-model performance pending',
    observation=str(observed_path.relative_to(ROOT)),observation_sha256=sha(observed_path),
    observed_at=observation['observed_at'],label=p['label'],plan_sha256=sha(H/'window-plan.json'),
    admission=live['admission'],completed_commands=[x for x in live['progress']if x.get('event')=='case_complete'],
    completed_profile_proofs=live['completed_profile_proofs'],
    remote_supervisor_identity_verified=True,local_launch_child=dict(pid=pid,start_ticks=12336360),
    local_tool_session_id=68901,local_launch_child_verified_live=True,
    CPU_method_refusals=len(read(H/'method-checks.json')['negative_controls']),
    fresh_state_refusals=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
    exact_R744_binary_sha256=p['control_binary_sha256'],new_binary_or_kernel=False,
    full_context_performance_complete=False,normal_default_changed=False,MTP_optimization_paused=True,
    owned_GPU_work_remaining=True,future_grant=False)
(H/'active-checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
state_path=H.parent/'CURRENT.json'
state=read(state_path)
assert state['latest_actual_model_result']['label']=='R745-r2'
state['active_window']=dict(label=p['label'],plan_sha256=checkpoint['plan_sha256'],
    status='admitted;not terminal',checkpoint=str((H/'active-checkpoint.json').relative_to(ROOT)),
    observed_at=checkpoint['observed_at'],supervisor_pid=live['admission']['supervisor_pid'],
    supervisor_start_ticks=live['admission']['supervisor_start_ticks'],
    local_tool_session_id=68901,completed_commands=len(checkpoint['completed_commands']),total_commands=8,
    whole_seconds=12000,CPU_limit_C=100,leases=[],ports=[],lease_policy=p['lease_policy'],future_grant=False)
state['active_gpu_window']=state['active_window']
state['owned_gpu_work_remaining']=state['owned_GPU_work_remaining']=True
state['runtime']=dict(active_window=state['active_window'],last_live_observation=checkpoint['observation'])
state['current_work']='R746 exact Q8 CU-mode full2K..256K comparison is admitted and live; no final performance result yet.'
state['next_action']=state['next']='Poll the existing R746 tool session68901 or verify its exact PID/start;never restart on observation timeout. After terminal keeper status,collect/hash,exact replay,integer-time publication and two external scans. Decide normal admission from all128 contexts/orders;normalR718 selected,MTPpaused.'
state['pending_frozen_scope']=None
state['current_goal_turn_classification']='progress:212full-context method refusals,22fresh-state controls,fresh freeze,actual remote preflights/admission and first256Kprofile pass;window still live'
state['updated_at']=checkpoint['observed_at']
state_path.write_text(json.dumps(state,indent=2)+'\n')
v=ROOT/'docs/development/validation/qwen-q8-cu-mode-model256k-r746-2026-11-05-pending.json'
v.write_bytes((H/'active-checkpoint.json').read_bytes())
print(json.dumps(dict(passed=True,admitted=True,completed_commands=len(checkpoint['completed_commands']),
    performance_pending=True,existing_tool_session=68901,new_GPU_job=False)))
