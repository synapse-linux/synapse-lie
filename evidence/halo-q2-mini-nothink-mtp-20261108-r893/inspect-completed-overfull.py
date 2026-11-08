# SPDX-License-Identifier: MIT
"""Read the completed original overfull receipt and recurrence; no model call."""
import hashlib
import json
from pathlib import Path
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
PIN = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw = (HOME/'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == PIN
plan = json.loads(raw)
modules = [ROOT/'tools/qualification'/name for name in ('mini_trajectory_audit.py','mini_periodic_fingerprints.py')]
source = '\n'.join(path.read_text() for path in modules) + '\n' + r'''
import importlib.util
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<=32*1024**2
 assert path.resolve().is_relative_to(base.resolve())
 return json.loads(path.read_bytes())
assert sha(base/'plan.json')==PIN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
def load(name,file):
 assert sha(base/file)==P['staged_sha256'][file]
 spec=importlib.util.spec_from_file_location(name,base/file)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module
reader=load('actual_frozen_native_trial_reader','trial_result.py')
policy=load('actual_frozen_C1_outcome_policy','executor_outcomes.py')
index=16;job=P['evaluation']['jobs'][index];task=job['task'];assert task=='overfull-hbox'
native=reader.result(base/'q2/benchmark/jobs'/job['job_name'],task)
session=read(base/'q2/session.json');stored=session['task_results'][index]
assert stored['task']==task and stored['result_sha256']==native['result_sha256']
assert stored['passed']is native['passed']and stored['rewards']==native['rewards']and stored['exception_info']==native['exception_info']
before_path,after_path=[base/'q2'/(task+'-'+suffix+'.json')for suffix in('before','after')]
before,after=read(before_path),read(after_path)
audit_path=base/'q2/task-metrics'/(task+'-audit.json');audit=read(audit_path)
assert audit['task_receipt_sha256']==native['result_sha256']
outcome=policy.classify(before,after,native);assert outcome==stored['executor_outcome']
phases={}
for phase in('prefill','decode'):
 counts={key:after['throughput'][phase][key]-before['throughput'][phase][key]for key in('calls','tokens','duration_ns','failed_calls')}
 assert all(type(v)is int and v>=0 for v in counts.values())
 counts['tokens_per_second']=counts['tokens']*1e9/counts['duration_ns']if counts['duration_ns']else None
 assert counts==audit['canonical_phase_deltas'][phase]
 phases[phase]=counts
started,finished=map(datetime.datetime.fromisoformat,(native['started_at'],native['finished_at']))
seconds=(finished-started).total_seconds();assert seconds==audit['task_wall_seconds']
command=next(row for row in session['commands']if row['name']=='runner-17')
assert type(command['actual_exit_code'])is int
error=native['exception_info']or{};trace=error.get('exception_traceback')or''
result=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=task,plan_sha256=PIN,
 native_passed=native['passed'],native_reward=native['rewards'],native_exception_type=error.get('exception_type'),
 HTTP400_invalid_messages_observed=bool('Error code: 400'in trace and 'invalid_messages'in trace),
 HTTP_status_literal_counts=dict(collections.Counter(re.findall(r'Error code: ([1-5][0-9]{2})',trace))),
 status_literals_are_not_distinct_requests=True,native_result_sha256=native['result_sha256'],
 native_started_at=native['started_at'],native_finished_at=native['finished_at'],original_task_wall_seconds=seconds,
 original_CLI_exit_code=command['actual_exit_code'],original_CLI_wall_seconds=command['wall_seconds'],
 before_sha256=sha(before_path),after_sha256=sha(after_path),audit_sha256=sha(audit_path),
 canonical_phase_deltas=phases,executor_outcome=outcome,MTP=audit['mtp'],reasoning_tokens=audit['reasoning_tokens'])
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'));assert len(paths)==1
trajectory=read(paths[0]);result['native_trajectory_sha256']=sha(paths[0]);result['trajectory']=summarize(trajectory)
keys=[]
for step in trajectory['steps']:
 if step['source']!='agent':continue
 actions=[fingerprint(dict(function=call.get('function_name'),arguments=call['arguments']))for call in(step.get('tool_calls')or[])]
 feedback=[item['content']for item in(step.get('observation')or{}).get('results',[])]
 keys.append(fingerprint(dict(message=step.get('message'),actions=actions,feedback=feedback)))
seen=result['trajectory']['exact_message_action_observation_roundtrips'];counts=collections.Counter(keys)
assert seen['total']==len(keys)and seen['distinct']==len(counts)
assert seen['most_frequent']==[dict(sha256=k,count=v)for k,v in counts.most_common(5)]
result['periodic_roundtrips']=periodic_runs(keys)
positive=[s['metrics']['prompt_tokens']for s in trajectory['steps']if s['source']=='agent'and s['metrics']['prompt_tokens']>0]
result['native_positive_usage_max_prompt_tokens']=max(positive,default=None)
result.update(actual_rejected_wire_messages_array_observed=False,primary_neural_loop_cause_established=False,
 complete_window_collected=False,quality_verdict_changed=False,new_model_request=False,new_GPU_work=False,
 task_retried=False,original_harness_modified=False,raw_private_text_exported=False,future_grant=False)
print(json.dumps(result))
'''
source=source.replace('FROZEN_PLAN',repr(plan)).replace('PLAN_PIN',repr(PIN))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=result.returncode,read_only=True,
    observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    module_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()for path in modules},
    sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),stderr=result.stderr.decode(errors='replace'))
if result.returncode==0:record['observation']=json.loads(result.stdout)
else:record['stdout']=result.stdout.decode(errors='replace')
with(HOME/'completed-overfull-audit.json').open('x')as target:
    json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(actual_exit_code=result.returncode,record='completed-overfull-audit.json')))
raise SystemExit(result.returncode)
