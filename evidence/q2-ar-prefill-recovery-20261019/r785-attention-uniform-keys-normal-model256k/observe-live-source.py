# SPDX-License-Identifier: MIT
import datetime,hashlib,json,os
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-uniform-keys-normal-model256k-20261106-r785')
def read(p):return json.loads(p.read_bytes())
def proc(pid):
 try:
  a=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=pid,state=a[0],ppid=int(a[1]),process_group=int(a[2]),start_ticks=int(a[19]))
 except FileNotFoundError:return None
p=read(r/'plan.json');a=read(r/'admission.json');supervisor=proc(a['supervisor_pid']);assert supervisor and supervisor['start_ticks']==a['supervisor_start_ticks']
clients=[]
for d in Path('/sys/class/kfd/kfd/proc').iterdir():
 if not d.name.isdigit():continue
 pid=int(d.name);q=proc(pid);chain=[]
 while q and len(chain)<30:
  chain.append(q)
  if q['pid']==supervisor['pid']:break
  q=proc(q['ppid'])
 assert chain and chain[-1]['pid']==supervisor['pid'],'Foreign GPU client observed'
 clients.append(dict(identity=chain[0],ancestor_chain=chain))
records=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
exits={x.name:read(x)for x in r.glob('*-exit.json')}
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],plan_sha256=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),admission=a,supervisor_live=supervisor,owned_KFD_clients=clients,keeper_progress=records,completed_cases=exits,CPU_mC=cpu,model_benchmark_complete=(r/'release.json').exists(),future_grant=False)))
