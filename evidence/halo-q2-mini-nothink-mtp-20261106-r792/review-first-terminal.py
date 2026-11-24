# SPDX-License-Identifier: MIT
"""CPU/read-only original first-task receipt reconciliation, not suite review."""
import collections,datetime,hashlib,json,math,sys
from pathlib import Path
root=Path(sys.argv[1]);receipt_path=root/'partial-read-receipt.json';receipt=json.loads(receipt_path.read_bytes())
for entry in receipt['files']:
 p=root/'original'/entry['path'];raw=p.read_bytes();assert len(raw)==entry['bytes']and hashlib.sha256(raw).hexdigest()==entry['sha256']
results=[]
for p in(root/'original').rglob('result.json'):
 d=json.loads(p.read_bytes())
 if d.get('task_name')=='terminal-bench/break-filter-js-from-html':results.append((p,d))
assert len(results)==1
result_path,native=results[0];task=receipt['first_task'];assert task['task']=='break-filter-js-from-html'
assert hashlib.sha256(result_path.read_bytes()).hexdigest()==task['result_sha256']
assert native['verifier_result']['rewards']==task['rewards']=={'reward':0.0}and task['passed']is False
assert native['exception_info']['exception_type']==task['exception_info']['exception_type']=='AgentTimeoutError'
assert '10800.0 seconds'in native['exception_info']['exception_message']
a=datetime.datetime.fromisoformat(native['started_at']);b=datetime.datetime.fromisoformat(native['finished_at']);assert a.tzinfo==b.tzinfo
wall=(b-a).total_seconds();assert math.isclose(wall,task['diagnostics']['task_wall_seconds'],abs_tol=1e-6)
trajectory_path=next((root/'original').rglob('trajectory.json'));trajectory=json.loads(trajectory_path.read_bytes())
turns=[s for s in trajectory['steps']if s.get('source')=='agent'];runs=[];previous=None;current=[];identities=[]
for step in turns:
 calls=[{k:v for k,v in call.items()if k not in('tool_call_id','id')}for call in(step.get('tool_calls')or[])]
 identity=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=calls),sort_keys=True).encode()).hexdigest();identities.append(identity)
 if identity!=previous:
  if len(current)>1:runs.append(dict(first_step=current[0],last_step=current[-1],turns=len(current),identity_sha256=previous))
  current=[];previous=identity
 current.append(step['step_id'])
if len(current)>1:runs.append(dict(first_step=current[0],last_step=current[-1],turns=len(current),identity_sha256=previous))
phases=task['diagnostics']['canonical_phase_deltas'];recorded_ns=0
for name,value in phases.items():
 assert name in('prefill','decode')and type(value['duration_ns'])is int and value['duration_ns']>0 and value['failed_calls']==0
 assert math.isclose(value['tokens']/value['duration_ns']*1e9,value['tokens_per_second'],rel_tol=1e-10)
 recorded_ns+=value['duration_ns']
recorded_seconds=recorded_ns/1e9;assert recorded_seconds<=wall
out=dict(read_only=True,partial_task_reconciliation_passed=True,full_suite_complete=False,GPU_work_started=False,new_task=False,
 task=task['task'],original_reward=task['rewards'],original_exception=native['exception_info']['exception_type'],
 original_agent_timeout_seconds=10800,original_task_wall_seconds=wall,runner_exit=task['runner_exit'],
 agent_turns=len(turns),distinct_normalized_agent_turns=len(set(identities)),identical_consecutive_agent_runs=runs,
 normalization='Message and complete tool calls, generated call IDs removed; no semantic rewriting.',
 reasoning_tokens=task['diagnostics']['reasoning_tokens'],MTP=task['diagnostics']['mtp'],core_phases=phases,
 recorded_prefill_plus_decode_seconds=recorded_seconds,recorded_core_phase_fraction_of_task_wall=recorded_seconds/wall,
 wall_outside_recorded_core_phases_seconds=wall-recorded_seconds,
 attribution_scope='C1 task wall minus the two recorded core phase intervals. Remainder is unassigned; not a GPU idle, CPU utilization or harness-defect measurement.',
 causal_attribution_to_MTP_cache_template_kernel=False,exact_raw_HTTP_or_physical_request_ID_history_available=False,
 raw_original_timestamps=dict(started_at=native['started_at'],finished_at=native['finished_at'],exception_at=native['exception_info']['occurred_at']),
 timestamp_policy='Preserve native offset-free timestamps; elapsed time uses their common clock, not inferred UTC.',
 source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [receipt_path,result_path,trajectory_path]})
with(root/'first-task-reconciliation.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k not in ['core_phases','source_sha256','raw_original_timestamps']},indent=2))
