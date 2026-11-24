# SPDX-License-Identifier: MIT
"""Read pinned public wait/save code and numeric active-task progress only."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
WANT='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
raw=(H/'window-plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
p=json.loads(raw)
source=r'''import ast,datetime,hashlib,json,math,re,time
from pathlib import Path
P=PLAN;WANT=EXPECTED
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
assert sha(base/'plan.json')==WANT
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
tail=json.loads(Path(P['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==P['label']and tail['event']=='window_admit'
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=WANT,
 public_sources={},runtime=None,new_model_request=False,new_GPU_work=False,harness_modified=False,future_grant=False)
specs={'agents/terminus_2/terminus_2.py':{'_save_trajectory','_run_agent_loop','_execute_commands'},
       'agents/terminus_2/tmux_session.py':{'send_keys','_send_non_blocking_keys','_send_blocking_keys'}}
for name,methods in specs.items():
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<512*1024
 assert sha(path)==P['harbor_original_sources'][name]
 text=path.read_text();lines=text.splitlines();tree=ast.parse(text);matches=[]
 for node in ast.walk(tree):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))and node.name in methods:
   keep=set()
   for i in range(node.lineno-1,node.end_lineno):
    if re.search(r'await|duration|timeout|sleep|timestamp|trajectory|task_complete|append\(|save|final_metrics',lines[i]):
     keep.update(range(max(node.lineno-1,i-1),min(node.end_lineno,i+2)))
   matches.append(dict(method=node.name,first_line=node.lineno,last_line=node.end_lineno,
     selected_public_source=[dict(line=i+1,text=lines[i])for i in sorted(keep)][:100]))
 out['public_sources'][name]=dict(sha256=sha(path),methods=matches)
def read(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<=32*1024**2
 for i in range(3):
  try:return json.loads(path.read_bytes())
  except json.JSONDecodeError:
   if i==2:raise
   time.sleep(.1)
session=read(base/'q2/session.json');command=session['commands'][-1]
assert command['name'].startswith('runner-')and command['name'][7:].isdigit()and 'actual_exit_code'not in command
index=int(command['name'][7:])-1;job=P['evaluation']['jobs'][index]
assert 0<=index<len(P['evaluation']['jobs'])and len(session['task_results'])==index
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'))
assert len(paths)==1
trajectory=read(paths[0]);durations=[];argument_key_sets=set()
for step in trajectory['steps']:
 for call in step.get('tool_calls')or[]:
  args=call['arguments'];argument_key_sets.add(tuple(sorted(args)))
  if 'duration'in args:
   value=args['duration'];assert type(value)in(int,float)and math.isfinite(value)and value>=0
   durations.append(value)
runtime=dict(task=job['task'],frozen_plan_index=index,session_state=session['state'],
 native_trajectory_sha256=sha(paths[0]),saved_agent_steps=sum(s['source']=='agent'for s in trajectory['steps']),
 requested_terminal_duration_count=len(durations),requested_terminal_duration_sum_seconds=sum(durations),
 requested_terminal_duration_max_seconds=max(durations,default=None),
 requested_terminal_duration_values_are_not_measured_wall=True,argument_key_sets=[list(k)for k in sorted(argument_key_sets)],files={})
trial=paths[0].parent.parent
for name in('trial.log','result.json','agent/trajectory.json','agent/agent.log','verifier/test-stdout.txt','verifier/test-stderr.txt','verifier/reward.txt','verifier/reward.json'):
 path=trial/name
 assert not path.is_symlink()
 runtime['files'][name]=dict(present=path.is_file(),bytes=path.stat().st_size if path.is_file()else None,mtime_ns=path.stat().st_mtime_ns if path.is_file()else None)
later=read(base/'q2/session.json')
if later['state']==session['state']and later['commands'][-1]['name']==command['name']and 'actual_exit_code'not in later['commands'][-1]:
 out['runtime']=runtime
else:out['runtime_unavailable_reason']='Original task boundary changed during read-only probe'
print(json.dumps(out))
'''.replace('PLAN',repr(p)).replace('EXPECTED',repr(WANT))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
x=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=45)
record=dict(actual_exit_code=x.returncode,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(),stderr=x.stderr.decode(errors='replace'),read_only=True)
if x.returncode==0:record['observation']=json.loads(x.stdout)
else:record['stdout']=x.stdout.decode(errors='replace')
with(H/'native-wait-audit.json').open('x')as target:json.dump(record,target,indent=2);target.write('\n')
print(json.dumps(dict(actual_exit_code=x.returncode,runtime=record.get('observation',{}).get('runtime'),new_model_request=False)))
raise SystemExit(x.returncode)
