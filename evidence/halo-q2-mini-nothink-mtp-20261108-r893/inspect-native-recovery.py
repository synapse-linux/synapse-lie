# SPDX-License-Identifier: MIT
"""Read pinned original recovery code and count public log categories only."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXPECTED = "201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741"
raw = (HERE / "window-plan.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED
plan = json.loads(raw)
source = r'''import ast,datetime,hashlib,json,re,time
from pathlib import Path
P=PLAN;EXPECTED=PIN
base=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']
sha=lambda b:hashlib.sha256(b).hexdigest()
def read_json(path):
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<32*1024**2
 for attempt in range(3):
  try:return json.loads(path.read_bytes())
  except json.JSONDecodeError:
   if attempt==2:raise
   time.sleep(.1)
assert sha((base/'plan.json').read_bytes())==EXPECTED
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==P['boot_id']
tail=json.loads(Path(P['registry_path']).read_bytes().splitlines()[-1])
assert tail['label']==P['label']and tail['event']=='window_admit'
session=read_json(base/'q2/session.json');command=session['commands'][-1]
assert command['name'].startswith('runner-')and 'actual_exit_code'not in command
index=int(command['name'][7:])-1
assert 0<=index<len(P['evaluation']['jobs'])and len(session['task_results'])==index
job=P['evaluation']['jobs'][index]
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=EXPECTED,
 task=job['task'],frozen_plan_index=index,session_state=session['state'],public_sources={},
 new_model_request=False,new_GPU_work=False,harness_modified=False,raw_private_text_exported=False,future_grant=False)
categories=[]
names=('agents/terminus_2/terminus_2.py','llms/chat.py','llms/lite_llm.py')
for name in names:
 path=Path(P['harbor_original_source_root'])/name
 assert path.is_file()and not path.is_symlink()and path.stat().st_size<512*1024
 data=path.read_bytes();assert sha(data)==P['harbor_original_sources'][name]
 text=data.decode();lines=text.splitlines();tree=ast.parse(text);methods=[];log_literals=[]
 for node in ast.walk(tree):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
   if name.endswith('terminus_2.py')and re.search(r'query_llm|handle_llm|run_agent_loop|summar|trajectory|save',node.name):
    selected=set()
    for i in range(node.lineno-1,node.end_lineno):
     if re.search(r'parse|summar|save|retry|error|context|continue|break|append\(|_write|dump\(',lines[i],re.I):
      selected.update(range(max(node.lineno-1,i-1),min(node.end_lineno,i+2)))
    methods.append(dict(name=node.name,first_line=node.lineno,last_line=node.end_lineno,
     selected_public_source=[dict(line=i+1,text=lines[i])for i in sorted(selected)]))
  if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr in('warning','error','info','debug')and node.args:
   arg=node.args[0]
   prefix=arg.value if isinstance(arg,ast.Constant)and isinstance(arg.value,str)else ''
   if isinstance(arg,ast.JoinedStr):
    prefix=''
    for value in arg.values:
     if not isinstance(value,ast.Constant)or not isinstance(value.value,str):break
     prefix+=value.value
   prefix=prefix.split('%')[0].strip()
   if len(prefix)>=12:
    log_literals.append(dict(line=node.lineno,level=node.func.attr,public_prefix=prefix))
    categories.append((name,node.lineno,node.func.attr,prefix))
 out['public_sources'][name]=dict(sha256=sha(data),methods=methods,log_literals=log_literals)
paths=list((base/'q2/benchmark/jobs'/job['job_name']).glob('*__*/agent/trajectory.json'))
assert len(paths)==1
trial=paths[0].parent.parent;logpath=trial/'trial.log'
assert logpath.is_file()and not logpath.is_symlink()and logpath.stat().st_size<32*1024**2
lograw=logpath.read_bytes();logtext=lograw.decode(errors='replace')
out['native_log']=dict(sha256=sha(lograw),bytes=len(lograw),mtime_ns=logpath.stat().st_mtime_ns,
 public_source_category_counts=[dict(source=name,line=line,level=level,public_prefix=prefix,count=logtext.count(prefix))
  for name,line,level,prefix in categories if logtext.count(prefix)],
 counts_are_literal_occurrences_not_distinct_failures=True)
t=read_json(paths[0]);out['saved_trajectory']=dict(sha256=sha(paths[0].read_bytes()),
 agent_steps=sum(s.get('source')=='agent'for s in t['steps']),
 last_agent_timestamp=next((s.get('timestamp')for s in reversed(t['steps'])if s.get('source')=='agent'),None))
later=read_json(base/'q2/session.json')
assert later['state']==session['state']and later['commands'][-1]['name']==command['name']and 'actual_exit_code'not in later['commands'][-1]
print(json.dumps(out))
'''.replace("PLAN", repr(plan)).replace("PIN", repr(EXPECTED))
argv = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes", "paperboy@192.168.5.157", "env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -"]
result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=60)
record = dict(actual_exit_code=result.returncode, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sent_source_sha256=hashlib.sha256(source.encode()).hexdigest(), read_only=True, stderr=result.stderr.decode(errors="replace"))
if result.returncode == 0:
    record["observation"] = json.loads(result.stdout)
else:
    record["stdout"] = result.stdout.decode(errors="replace")
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
target = HERE / ("native-recovery-audit-" + stamp + ".json")
with target.open("x") as output:
    json.dump(record, output, indent=2)
    output.write("\n")
print(json.dumps(dict(actual_exit_code=result.returncode, record=str(target), categories=record.get("observation", {}).get("native_log"), saved_trajectory=record.get("observation", {}).get("saved_trajectory"))))
raise SystemExit(result.returncode)
