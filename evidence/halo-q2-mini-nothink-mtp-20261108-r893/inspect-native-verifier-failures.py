# SPDX-License-Identifier: MIT
"""Read completed original verifier reports; export counts/categories/hashes only."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
PIN='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==PIN
plan=json.loads(raw)
source=r'''import collections,datetime,hashlib,importlib.util,json,re,time
from pathlib import Path
P=FROZEN_PLAN;PIN=PLAN_PIN
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
inputs={}
def bound(path):
 assert path.is_file()and not path.is_symlink()and path.resolve().is_relative_to(base.resolve())
 assert path.stat().st_size<=32*1024**2
 raw=path.read_bytes();inputs[str(path.relative_to(base))]=hashlib.sha256(raw).hexdigest()
 return raw
def read(path):
 for attempt in range(3):
  try:return json.loads(bound(path))
  except json.JSONDecodeError:
   if attempt==2:raise
   time.sleep(.1)
assert sha(base/'plan.json')==PIN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
def load(name,filename):
 path=base/filename;assert sha(path)==P['staged_sha256'][filename]
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
reader=load('original_verifier_trial_reader','trial_result.py')
policy=load('original_verifier_dispatch_policy','executor_outcomes.py')
session=read(base/'q2/session.json');completed=session['task_results']
assert 13<=len(completed)<=18
patterns={name:re.compile(pattern,re.I|re.M)for name,pattern in{
 'assertion':r'AssertionError|^E\s+assert\b',
 'file_missing':r'FileNotFoundError|No such file or directory',
 'connection_error':r'ConnectionError|ConnectionRefusedError|connection refused|Failed to establish a new connection',
 'timeout':r'TimeoutError|timed out','JSON_decode_error':r'JSONDecodeError',
 'runtime_error':r'RuntimeError','tmux_absent':r'no server running on /tmp/tmux',
 'permission_error':r'PermissionError|Permission denied'}.items()}
rows=[];excluded=[]
for index,stored in enumerate(completed):
 job=P['evaluation']['jobs'][index];task=job['task'];assert stored['task']==task
 if stored['passed']:continue
 native=reader.result(base/'q2/benchmark/jobs'/job['job_name'],task)
 for key in('task','result_sha256','passed','rewards','exception_info'):assert stored[key]==native[key]
 if native['exception_info']is not None:
  excluded.append(dict(task=task,native_result_sha256=native['result_sha256'],exception_type=native['exception_info']['exception_type']));continue
 assert native['rewards']=={'reward':0.0}and native['passed']is False
 receipt=Path(native['result_path']);assert sha(receipt)==native['result_sha256'];raw=read(receipt)
 before_path,after_path=[base/'q2'/(task+'-'+suffix+'.json')for suffix in('before','after')]
 before,after=read(before_path),read(after_path)
 audit=read(base/'q2/task-metrics'/(task+'-audit.json'));assert audit['task_receipt_sha256']==native['result_sha256']
 outcome=policy.classify(before,after,native);assert outcome==stored['executor_outcome']
 command=next(c for c in session['commands']if c['name']=='runner-'+str(index+1).zfill(2))
 assert type(command['actual_exit_code'])is int
 row=dict(task=task,native_result_sha256=native['result_sha256'],native_reward=0,native_exception_type=None,
  original_task_wall_seconds=audit['task_wall_seconds'],original_CLI_exit_code=command['actual_exit_code'],
  executor_outcome=outcome,completed_phase_failed_calls={phase:audit['canonical_phase_deltas'][phase]['failed_calls']for phase in('prefill','decode')},
  scheduler_deltas={key:after['scheduler'][key]-before['scheduler'][key]for key in('completed','failed','cancelled','output_validation_errors')},
  recorded_token_loop_deltas={key:after['token_loops'][key]-before['token_loops'][key]for key in('episodes','detected_jobs','stopped_jobs')},
  MTP=audit['mtp'],verifier_report_present=False,verifier_phase_markers={})
 for key,value in raw.items():
  if key.startswith('verifier')and isinstance(value,dict)and'started_at'in value and'finished_at'in value:
   row['verifier_phase_markers'][key]=dict(started=bool(value['started_at']),finished=bool(value['finished_at']))
 ctrf_path=receipt.parent/'verifier/ctrf.json'
 if ctrf_path.is_file():
  ctrf=read(ctrf_path)['results'];tests=ctrf['tests'];summary=ctrf['summary'];counts=collections.Counter(test['status']for test in tests)
  assert type(summary['tests'])is int and summary['tests']==len(tests)
  assert set(counts)<={'passed','failed','skipped','pending','other'}
  for status in('passed','failed','skipped','pending','other'):
   assert type(summary[status])is int and summary[status]>=0 and summary[status]==counts[status]
  failures=[]
  for test in tests:
   if test['status']!='failed':continue
   assert isinstance(test['name'],str)and isinstance(test.get('message',''),str)and isinstance(test.get('trace',''),str)
   message=test.get('message','');trace=test.get('trace','');text=message+'\n'+trace
   failures.append(dict(name_sha256=hashlib.sha256(test['name'].encode()).hexdigest(),message_sha256=hashlib.sha256(message.encode()).hexdigest(),
    trace_sha256=hashlib.sha256(trace.encode()).hexdigest(),closed_tag_occurrences={name:len(rx.findall(text))for name,rx in patterns.items()}))
  row.update(verifier_report_present=True,verifier_report_sha256=sha(ctrf_path),native_verifier_summary={key:summary[key]for key in('tests','passed','failed','skipped','pending','other')},failed_native_tests=failures)
 # Recheck the pinned original task inputs, not just the generated report.
 prefix='tasks/'+task+'/'
 checked={}
 for name,pin in P['benchmark_source_manifest']['files'].items():
  if not name.startswith(prefix):continue
  path=base/'q2/benchmark'/name
  assert sha(path)==pin
  checked[name]=pin
 assert checked
 row['original_task_source_sha256']=checked
 rows.append(row)
assert {'sqlite-with-gcov','sparql-university','llm-inference-batching-scheduler','configure-git-webserver'}<={row['task']for row in rows}
later=read(base/'q2/session.json');assert later['task_results'][:len(completed)]==completed
totals={key:sum(row['native_verifier_summary'][key]for row in rows if row['verifier_report_present'])for key in('tests','passed','failed','skipped','pending','other')}
print(json.dumps(dict(schema='lie.original-Mini-completed-verifier-observation.v1',observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=PIN,session_state=later['state'],completed_task_snapshot=len(completed),completed_tasks_at_end=len(later['task_results']),
 native_reward_zero_no_exception_tasks=rows,native_exception_tasks_excluded=excluded,native_verifier_totals=totals,
 all_selected_have_native_verifier_report=all(row['verifier_report_present']for row in rows),read_input_sha256=inputs,
 literal_tags_are_not_distinct_failures=True,quality_verdicts_changed=False,engine_or_model_root_cause_proven=False,
 actual_private_F32_control_used=False,complete_window_collected=False,new_model_request=False,new_GPU_work=False,
 harness_or_runtime_modified=False,raw_private_text_exported=False,future_grant=False)))
'''
for key,value in {'FROZEN_PLAN':plan,'PLAN_PIN':PIN}.items():
    assert source.count(key)==1
    source=source.replace(key,repr(value))
ast.parse(source)
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=r.returncode,read_only=True,
 observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
 stderr=r.stderr.decode(errors='replace'))
if r.returncode==0:record['observation']=json.loads(r.stdout)
else:record['stdout']=r.stdout.decode(errors='replace')
with(H/'completed-native-verifier-failure-audit.json').open('x')as stream:json.dump(record,stream,indent=2);stream.write('\n')
print(json.dumps(dict(actual_exit_code=r.returncode,record=str(H/'completed-native-verifier-failure-audit.json'))))
raise SystemExit(r.returncode)
