# SPDX-License-Identifier: MIT
"""Read only source-bound numeric task audits; never export interaction text."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
plan_bytes = (H / 'window-plan.json').read_bytes()
plan = json.loads(plan_bytes)
want = hashlib.sha256(plan_bytes).hexdigest()
parameters = {k: plan[k] for k in ('label', 'boot_id', 'evaluation')}
parameters['session_sha256'] = plan['staged_sha256']['session.py']
source = r'''import datetime,hashlib,json,time
from pathlib import Path
p=PARAMETERS;want=WANT
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda raw:hashlib.sha256(raw).hexdigest()
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha((base/'plan.json').read_bytes())==want
assert sha((base/'session.py').read_bytes())==p['session_sha256']
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<=4*1024**2
 for attempt in range(3):
  raw=path.read_bytes()
  try:return json.loads(raw),sha(raw)
  except json.JSONDecodeError:
   if attempt==2:raise
   time.sleep(.1)
def number(value):
 assert type(value)is int and 0<=value<1<<64
 return value
session,session_sha=read(base/'q2/session.json')
completed=session.get('task_results',[])
jobs=p['evaluation']['jobs'];assert len(completed)<=len(jobs)==19
rows=[];totals={k:0 for k in ('observed_tokens','detected_jobs','episodes','stopped_jobs')}
previous=None;first=None
for index,value in enumerate(completed):
 job=jobs[index];assert value['task']==job['task']
 before,before_sha=read(base/'q2'/(job['task']+'-before.json'))
 after,after_sha=read(base/'q2'/(job['task']+'-after.json'))
 audit,audit_sha=read(base/'q2/task-metrics'/(job['task']+'-audit.json'))
 assert audit==value['diagnostics'] and audit['task']==job['task']
 assert audit['task_receipt_sha256']==value['result_sha256']
 a,b=before['token_loops'],after['token_loops']
 assert audit['loops_before']==a and audit['loops_after']==b
 if previous is not None:
  assert all(a[k]==previous[k]for k in totals),'Gap in recorded task loop counters'
 else:first=a
 delta={k:number(b[k])-number(a[k])for k in totals}
 assert all(v>=0 for v in delta.values())
 for k,v in delta.items():totals[k]+=v
 previous=b
 failed={}
 for phase in ('prefill','decode'):
  v=number(after['throughput'][phase]['failed_calls'])-number(before['throughput'][phase]['failed_calls'])
  assert v==audit['canonical_phase_deltas'][phase]['failed_calls']and v>=0
  failed[phase]=v
 errors={k:number(after['scheduler'][k])-number(before['scheduler'][k])
         for k in ('completed','cancelled','failed','output_validation_errors')}
 assert all(v>=0 for v in errors.values())
 last=None
 if delta['episodes']:
  observed=b.get('last');assert isinstance(observed,dict)
  last={k:observed.get(k)for k in ('job_id','start_offset','detected_at','end_offset','period_tokens','repetitions')}
  assert all(type(v)is int and v>=0 for v in last.values())
  last.update(phase=observed['phase']if observed['phase']in('answer','reasoning')else'other',
    active_suffix=observed.get('active_suffix')is True,stopped=observed.get('stopped')is True)
 exception=value.get('exception_info')
 kind=exception.get('exception_type')if isinstance(exception,dict)else None
 assert kind in (None,'AgentTimeoutError','RuntimeError','ValueError','EnvironmentStartTimeoutError')
 rows.append(dict(index=index+1,task=job['task'],passed=value['passed'],exception_type=kind,
  original_wall_seconds=audit['task_wall_seconds'],reasoning_tokens=number(audit['reasoning_tokens']),
  loop_delta=delta,last_new_episode=last,scheduler_deltas=errors,completed_phase_failed_calls=failed,
  audit_sha256=audit_sha,before_sha256=before_sha,after_sha256=after_sha,
  original_task_receipt_sha256=value['result_sha256']))
if previous is not None:assert all(totals[k]==previous[k]-first[k]for k in totals)
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=want,session_sha256=session_sha,session_source_sha256=p['session_sha256'],
 completed=len(rows),requested=19,partial=len(rows)<19,tasks=rows,
 consecutive_task_counter_boundaries_match=True,loop_totals=totals,
 full_interactions_or_log_lines_exported=False,new_model_request=False,new_GPU_work=False,
 source_bound_read_only=True,future_grant=False)))
'''.replace('PARAMETERS', repr(parameters)).replace('WANT', repr(want))
argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
record = dict(actual_exit_code=result.returncode, read_only=True, new_GPU_work=False,
    local_reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    remote_reader_sha256=hashlib.sha256(source.encode()).hexdigest(), future_grant=False)
if result.returncode == 0:
    record['observed'] = json.loads(result.stdout)
else:
    record['stderr'] = result.stderr.decode(errors='replace')
with (H / ('task-loop-attribution-' + stamp + '.json')).open('x') as output:
    json.dump(record, output, indent=2);output.write('\n')
projection = {k: v for k, v in record.items() if k != 'observed'}
if 'observed' in record:
    value = record['observed']
    projection.update(completed=value['completed'], partial=value['partial'], loop_totals=value['loop_totals'],
        tasks_with_new_episodes=[row for row in value['tasks'] if row['loop_delta']['episodes']])
print(json.dumps(projection, indent=2))
raise SystemExit(result.returncode)
