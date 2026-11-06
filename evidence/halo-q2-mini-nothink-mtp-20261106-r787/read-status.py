# SPDX-License-Identifier: MIT
"""Bounded read-only Mini observation; never starts/restarts inference or a task."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
draft=json.loads((H/'plan-draft.json').read_bytes())
want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()if (H/'window-plan.json').is_file()else None
source=r'''import datetime,hashlib,json,time,urllib.request
from pathlib import Path
p=DRAFT;expected=WANT
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
def identity(pid):
 try:
  a=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=pid,state=a[0],parent=int(a[1]),group=int(a[2]),start_ticks=int(a[19]))
 except (FileNotFoundError,ProcessLookupError):return None
def read(path):
 if not path.is_file():return None
 assert not path.is_symlink()and path.stat().st_size<=32*1024**2
 for i in range(3):
  try:return json.loads(path.read_bytes())
  except json.JSONDecodeError:
   if i==2:raise
   time.sleep(.1)
def exact(row):
 if not row:return None
 live=identity(row['pid'])
 return live if live and live['state']not in ('Z','X')and live['start_ticks']==row['start_ticks']else None
registry=Path(p['registry_path']).read_bytes();tail=json.loads(registry.splitlines()[-1])
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],
 registry_tail=tail,stage_present=base.exists(),new_GPU_work=False,new_task=False,restart_attempted=False)
if not base.exists():
 out['state']='NOT_STAGED_WAITING_FOR_PREDECESSOR'
 prior=Path(tail['receipt']).parent/'admission.json'
 admission=read(prior)
 if tail['event']=='window_admit'and admission:
  out['current_owner_live']=exact(dict(pid=admission['supervisor_pid'],start_ticks=admission['supervisor_start_ticks']))
else:
 raw=(base/'plan.json').read_bytes();digest=hashlib.sha256(raw).hexdigest()
 assert expected is not None and digest==expected
 live_plan=json.loads(raw);assert live_plan['label']==p['label']
 out['plan_sha256']=digest
 admission=read(base/'admission.json');release=read(base/'release.json')
 if admission:
  assert admission['plan_sha256']==digest
  out['keeper_live']=exact(dict(pid=admission['supervisor_pid'],start_ticks=admission['supervisor_start_ticks']))
 out['admission']=admission;out['release']=release
 session=read(base/'q2/session.json')
 if session:
  out['session_state']=session['state'];out['server_live']=exact(session.get('server'))
  commands=session.get('commands',[])
  out['active_commands']=[dict(name=c['name'],live_identity=exact(c.get('identity')),
       started_at=c['started_at'])for c in commands if 'actual_exit_code'not in c]
  out['completed_commands']=[dict(name=c['name'],actual_exit_code=c['actual_exit_code'],
       seconds=c.get('wall_seconds'))for c in commands if 'actual_exit_code'in c]
  out['tasks']=[dict(task=t['task'],passed=t['passed'],rewards=t['rewards'],
       exception=t['exception_info'],original_wall_seconds=t['diagnostics']['task_wall_seconds'],
       phase_rates={k:v['tokens_per_second']for k,v in t['diagnostics']['canonical_phase_deltas'].items()},
       MTP=t['diagnostics']['mtp'],reasoning_tokens=t['diagnostics']['reasoning_tokens'])
       for t in session.get('task_results',[])]
  if out['server_live']and session.get('ready_at'):
   with urllib.request.urlopen(p['management_endpoint']+'/actuator/llm',timeout=5)as response:
    raw=response.read(4*1024**2+1);assert len(raw)<=4*1024**2
    telemetry=json.loads(raw)
   out['live_core']=dict(ready=telemetry['ready'],MTP=telemetry['backend']['mtp'],
      scheduler=telemetry['scheduler'],completions=telemetry.get('completions'),
      token_loops=telemetry.get('token_loops'),throughput=telemetry['throughput'])
 out['state']='RELEASED'if release else 'ADMITTED'if admission else 'STAGED_NOT_ADMITTED'
print(json.dumps(out))
'''.replace('DRAFT',repr(draft)).replace('WANT',repr(want))
command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(command,input=source.encode(),capture_output=True,timeout=45)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=dict(actual_exit_code=result.returncode,stdout=result.stdout.decode(errors='replace'),
    stderr=result.stderr.decode(errors='replace'),read_only=True,new_GPU_work=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if result.returncode==0:out['observed']=json.loads(result.stdout)
with (H/('status-'+stamp+'.json')).open('x')as output:json.dump(out,output,indent=2);output.write('\n')
print(json.dumps(out.get('observed',out),indent=2))
raise SystemExit(result.returncode)
