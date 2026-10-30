# SPDX-License-Identifier: MIT
"""Record the actual frozen long scope without calling a live run complete."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
p=read(H/'window-plan.json');tests=read(H/'method-checks.json');fresh=read(H/'freeze-checks.json')
observations=sorted(H.glob('observation-*.json'));assert observations
observation=read(observations[-1]);assert observation['actual_exit_code']==0
live=json.loads(observation['stdout']);assert live['plan_sha256']==sha(H/'window-plan.json')
assert live['admission']and not live['release']and live['kfd']
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n],n
assert tests['passed']and len(tests['negative_controls'])==206
assert fresh['passed']and len(fresh['invalid_fresh_states_rejected'])==21
for key in ['method','freeze-tests']:assert read(H/(key+'-thermal/result.json'))['exit_code']==0
record=dict(schema='lie.qwen.ssm-lds-colour-model256k-method.v1',passed=True,CPU_method_qualified=True,
 label=p['label'],plan_sha256=sha(H/'window-plan.json'),actual_GPU_admitted=True,
 actual_model_run_complete=False,actual_long_model_performance_assessed=False,
 admission=live['admission'],last_observation_path=str(observations[-1].relative_to(R)),
 current_case_at_observation=live['current_case'],all128frontiers_declared=True,physical_IDs_hash_bound=True,
 binary_or_kernel_rebuilt=False,same_binary=True,same_executable_path=True,
 method_negative_controls=206,fresh_state_negative_controls=21,
 original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256,diagnostic_frontiers=2,
 context_start=2048,context_max=262144,prefill_chunk=2048,generated_tokens=128,
 capacity=262273,AR=True,MTP=False,cache='RAM0/liveOFF/SSD0',normal_default_changed=False,
 selector='LIE_DIAG_SSM_LDS_COLOUR=0/1',unchanged_numeric_module='R620/R621',unchanged_products='R622',
 historical_output_ID_reference='R612 selected-native control warmup,all128frontiers/full128output IDs',historical_timings_reused=False,
 CPU_limit_C=100,whole_seconds=12000,profile_command_seconds=900,model_command_seconds=1500,
 review_seconds=300,stop_first_failure=True,leases=[],lease_policy='owner-waived-five-fds',ports=[],
 waived_checks_claimed=False,model_payload_hash=False,remote_build=False,foreign_cleanup=False,
 observed_driver_session_id='48992',observed_driver_pid=1501476,observed_driver_start_ticks=39939950,
 caller_and_buffers_unchanged=True,all_samples_required=True,arbitrary_gain_floor=None,
 context_cutoff_fitted_post_hoc=False,future_grant=False,goal_complete=False)
put(H/'method-result.json',record)
receipt=R/'docs/development/validation/qwen-ssm-lds-colour-model256k-method-2026-10-30.json';put(receipt,record)
state=H.parent/'CURRENT.json';x=read(state)
x['previous_goal_turn_classification']='progress:R622actual shared-core model8K test,PP+0.425908%,148hash/exact CPUreplay/owned closure/two scans committed5e8e5257e'
x['current_goal_turn_classification']='progress:R623full128frontier method,206CPU/21fresh-state gates,frozen actual GPU admission;long workload live'
x['r623']=dict(receipt=str(receipt.relative_to(R)),status='ACTUAL_GPU_ADMITTED_LONG_RUN_IN_PROGRESS',
 plan_sha256=record['plan_sha256'],model_result_pending=True,normal_default_changed=False)
active=dict(label=p['label'],plan_sha256=record['plan_sha256'],driver_session_id='48992',
 local_driver_pid=1501476,local_driver_start_ticks=39939950,
 remote_supervisor_pid=live['admission']['supervisor_pid'],remote_supervisor_start_ticks=live['admission']['supervisor_start_ticks'],
 admitted_at=live['admission']['at'],current_case_at_observation=live['current_case'],
 exact_scope_receipt=str(receipt.relative_to(R)),whole_seconds=12000,
 poll_existing_handle_only=True,restart_on_observation_timeout=False,future_grant=False)
x['active_runtime']=x['active_gpu_window']=active;x['owned_gpu_work_remaining']=True
next_step='Poll existing live R623driver session48992 and its exact remote owned scope;never restart on an observation timeout. Wait for terminal status,then collect all artifacts,verify strong/release/two external scans,replay exact saved CPU review,and publish every full256K context/sample before deciding. R584 remains selected,MTPpaused;2300PP/37AR open.'
for k in ['next','next_action','next_available_safe_action','current_work']:x[k]=next_step
x['goal_complete']=x['goal_achieved']=False;put(state,x)
print(json.dumps(dict(method_passed=True,actual_GPU_admitted=True,long_result_pending=True,driver_session_id='48992',plan_sha256=record['plan_sha256'])))
