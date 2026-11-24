# SPDX-License-Identifier: MIT
"""Verify one native completed trial and its counters without model requests."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
PLAN_SHA='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==PLAN_SHA
plan=json.loads(raw)
source=r'''import datetime,hashlib,importlib.util,json
from pathlib import Path
p=PLAN;wanted=EXPECTED
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
def read(q):
 assert q.is_file()and not q.is_symlink()and q.stat().st_size<=32*1024**2
 return json.loads(q.read_bytes())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(base/'plan.json')==wanted
tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==p['label']and tail['event']=='window_admit'
admission=read(base/'admission.json')
stat=Path('/proc',str(admission['supervisor_pid']),'stat').read_text().rsplit(') ',1)[1].split()
assert stat[0]not in('Z','X')and int(stat[19])==admission['supervisor_start_ticks']
def load(name,file):
 assert sha(base/file)==p['staged_sha256'][file]
 spec=importlib.util.spec_from_file_location(name,base/file)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module
trial=load('frozen_native_trial_reader','trial_result.py')
policy=load('frozen_C1_outcome_policy','executor_outcomes.py')
job=p['evaluation']['jobs'][0];task=job['task'];assert task=='fix-ocaml-gc'
native=trial.result(base/'q2/benchmark/jobs'/job['job_name'],task)
session=read(base/'q2/session.json')
stored=session['task_results'][0]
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
command=next(row for row in session['commands']if row['name']=='runner-01')
assert type(command['actual_exit_code'])is int
result=dict(passed=True,scope='Original task receipt and per-task counter audit, not complete-window review',
 observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],plan_sha256=wanted,
 task=task,native_passed=native['passed'],original_reward=native['rewards'],
 exception_type=(native['exception_info']or{}).get('exception_type'),
 original_task_seconds=seconds,command_wall_seconds=command['wall_seconds'],original_CLI_exit_code=command['actual_exit_code'],
 native_result_sha256=native['result_sha256'],task_audit_sha256=sha(audit_path),before_sha256=sha(before_path),after_sha256=sha(after_path),
 original_started_at=native['started_at'],original_finished_at=native['finished_at'],
 canonical_phase_deltas=phases,mtp=audit['mtp'],reasoning_tokens=audit['reasoning_tokens'],executor_outcome=outcome,
 remaining_task_loop_state=session['state'],complete_window_collected=False,final_independent_window_review_pending=True,
 GPU_work_started=False,new_model_request=False,original_task_retried=False,harness_modified=False,future_grant=False)
timing_keys=('owner_turns','owner_ns','owner_other_ns','owner_cpu_turns','owner_cpu_ns',
 'owner_snapshot_cpu_ns','owner_prepare_cpu_ns','owner_steering_cpu_ns','owner_slot_scan_cpu_ns','owner_store_cpu_ns',
 'poll_active_ns','poll_idle_ns','decode_gaps','decode_gap_ns','gap_other_service_ns','blocked_intervals','blocked_ns')
result['timing_snapshots']={}
for label,snapshot in [('before',before),('after',after)]:
 d=snapshot['diagnostics']
 result['timing_snapshots'][label]=dict(flags={key:d[key]for key in('enabled','valid','host_cpu_valid')},
  counters={key:d[key]for key in timing_keys},
  service={phase:{key:d[phase][key]for key in('calls','tokens','duration_ns','failed_calls','active','valid')}for phase in('prefill','decode','restore','capture')},
  preparation={key:snapshot['preparation'][key]for key in('available','timing_valid','submitted','bound','consumed','discarded','io_failures','observed_wait_ns','read_calls','read_bytes','cache_hits')},
  cache={key:snapshot['cache'][key]for key in('captures','lookups','hits','misses','reused_tokens','evictions','skipped','compressed_captures','ssd_enabled')},
  SSD={key:snapshot['cache']['ssd'][key]for key in('enabled','reads','writes','errors','cancelled','read_bytes','written_bytes','read_ns','write_ns')if key in snapshot['cache']['ssd']},
  unimplemented_latency_placeholder_nonnull=snapshot['latency']is not None)
raw_trial=read(Path(native['result_path']))
result['native_timestamp_phases']={}
for key,value in raw_trial.items():
 if isinstance(value,dict)and 'started_at'in value and 'finished_at'in value:
  if value['started_at']is None or value['finished_at']is None:
   result['native_timestamp_phases'][key]=dict(available=False)
  else:
   start=datetime.datetime.fromisoformat(value['started_at']);end=datetime.datetime.fromisoformat(value['finished_at'])
   assert end>=start
   result['native_timestamp_phases'][key]=dict(available=True,started_at=value['started_at'],finished_at=value['finished_at'],seconds=(end-start).total_seconds())
print(json.dumps(result))
'''.replace('PLAN',repr(plan)).replace('EXPECTED',repr(PLAN_SHA))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=result.returncode,read_only=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),stderr=result.stderr.decode(errors='replace'))
if result.returncode==0:record['observation']=json.loads(result.stdout)
else:record['stdout']=result.stdout.decode(errors='replace')
with(H/'completed-task-1-phase-timing-qualified-audit.json').open('x')as output:json.dump(record,output,indent=2);output.write('\n')
print(json.dumps(record.get('observation',record)))
raise SystemExit(result.returncode)
