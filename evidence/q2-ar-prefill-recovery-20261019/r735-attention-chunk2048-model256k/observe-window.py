# SPDX-License-Identifier: MIT
"""One bounded read-only observation of the same admitted keeper, never restart."""
import hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest();stem=sys.argv[1]
assert stem.isalnum()or all(c.isalnum()or c in '-_'for c in stem)
code='''import datetime,hashlib,json
from pathlib import Path
r=Path(ROOT);want=WANT
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
p=json.loads((r/'plan.json').read_bytes());ad=json.loads((r/'admission.json').read_bytes())
def proc(pid):
 try:
  a=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=pid,parent=int(a[1]),group=int(a[2]),start_ticks=int(a[19]))
 except FileNotFoundError:return None
supervisor=proc(ad['supervisor_pid']);kfd=[int(x.name)for x in Path('/sys/class/kfd/kfd/proc').iterdir()];clients=[]
for pid in kfd:
 chain=[];cur=pid
 for _ in range(64):
  state=proc(cur)
  if not state:break
  chain.append(state)
  if cur==ad['supervisor_pid']:break
  cur=state['parent']
 clients.append(dict(pid=pid,owned=any(x['pid']==ad['supervisor_pid']and x['start_ticks']==ad['supervisor_start_ticks']for x in chain),ancestry=chain))
exits=[]
for i,spec in enumerate(p['case_specs']):
 path=r/(str(i)+'-'+spec['name']+'-exit.json')
 if path.exists():exits.append(dict(index=i,case=spec['name'],exit=json.loads(path.read_bytes())))
progress=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
result=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=want,label=p['label'],
 admission=ad,supervisor=supervisor,supervisor_live_exact=bool(supervisor and supervisor['start_ticks']==ad['supervisor_start_ticks']),
 KFD=kfd,clients=clients,all_KFD_clients_owned=all(x['owned']for x in clients),command_exits=exits,
 recent_progress=progress[-4:],release_present=(r/'release.json').exists(),new_work_started=False,future_grant=False)
print(json.dumps(result))
'''.replace('ROOT',repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label'])).replace('WANT',repr(want))
q=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=40)
(H/(stem+'.stdout.json')).write_bytes(q.stdout);(H/(stem+'.stderr')).write_bytes(q.stderr);(H/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=q.returncode,read_only=True,new_work_started=False))+'\n');assert q.returncode==0,q.stderr.decode(errors='replace')
out=json.loads(q.stdout);assert out['plan_sha256']==want
print(json.dumps(dict(observed_at=out['observed_at'],supervisor_live_exact=out['supervisor_live_exact'],KFD=out['KFD'],all_KFD_clients_owned=out['all_KFD_clients_owned'],completed_commands=len(out['command_exits']),release_present=out['release_present'],current_event=out['recent_progress'][-1])))
