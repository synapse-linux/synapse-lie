# SPDX-License-Identifier: MIT
import contextlib,io,json
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()) as captured:
 exec(compile("# SPDX-License-Identifier: MIT\nimport datetime,hashlib,json,os\nfrom pathlib import Path\nr=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-uniform-keys-normal-model256k-20261106-r785')\ndef read(p):return json.loads(p.read_bytes())\ndef proc(pid):\n try:\n  a=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()\n  return dict(pid=pid,state=a[0],ppid=int(a[1]),process_group=int(a[2]),start_ticks=int(a[19]))\n except FileNotFoundError:return None\np=read(r/'plan.json');a=read(r/'admission.json');supervisor=proc(a['supervisor_pid']);assert supervisor and supervisor['start_ticks']==a['supervisor_start_ticks']\nclients=[]\nfor d in Path('/sys/class/kfd/kfd/proc').iterdir():\n if not d.name.isdigit():continue\n pid=int(d.name);q=proc(pid);chain=[]\n while q and len(chain)<30:\n  chain.append(q)\n  if q['pid']==supervisor['pid']:break\n  q=proc(q['ppid'])\n assert chain and chain[-1]['pid']==supervisor['pid'],'Foreign GPU client observed'\n clients.append(dict(identity=chain[0],ancestor_chain=chain))\nrecords=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]\nexits={x.name:read(x)for x in r.glob('*-exit.json')}\ncpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]\nprint(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=p['label'],plan_sha256=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),admission=a,supervisor_live=supervisor,owned_KFD_clients=clients,keeper_progress=records,completed_cases=exits,CPU_mC=cpu,model_benchmark_complete=(r/'release.json').exists(),future_grant=False)))\n",'pinned-observe-live','exec'))
result=json.loads(captured.getvalue());progress=[]
for index,spec in enumerate(p['case_specs']):
 if spec['profiled']:continue
 stem=str(index)+'-'+spec['name']
 if (r/(stem+'-exit.json')).exists():continue
 path=r/(stem+'.jsonl')
 if not path.exists():continue
 with path.open('rb')as f:
  size=f.seek(0,2);offset=max(0,size-65536);f.seek(offset)
  tail=f.read(65536)
  if offset:tail=tail.partition(b'\n')[2]
 points=[]
 for line in tail.splitlines():
  try:q=json.loads(line)
  except (ValueError,UnicodeDecodeError):continue
  if q.get('event')=='walk_point':
   n=q['prompt_tokens'];assert type(n)is int and n in p['depths'];points.append(n)
 progress.append(dict(case=spec['name'],warmup=spec['warmup'],last_completed_frontier_in_tail=max(points)if points else None,bounded_tail_bytes_read=len(tail),complete_case_review_passed=False))
result.update(active_walk_progress=progress,progress_is_not_final_qualification=True,model_throughput_assessed=False)
print(json.dumps(result))
