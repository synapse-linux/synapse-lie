# SPDX-License-Identifier: MIT
"""Bounded read-only progress: exact keeper identity and last completed model point."""
import datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
raw=(H/'window-plan.json').read_bytes();p=json.loads(raw);want=hashlib.sha256(raw).hexdigest()
assert want==(H/'window-plan.sha256').read_text().strip()
code=r'''import hashlib,json,re,signal
from pathlib import Path
signal.alarm(20)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
p=json.loads((r/'plan.json').read_bytes());a=json.loads((r/'admission.json').read_bytes())
assert a['plan_sha256']==WANT
stat=Path('/proc')/str(a['supervisor_pid'])/'stat'
alive=stat.exists()and int(stat.read_text().rsplit(') ',1)[1].split()[19])==a['supervisor_start_ticks']
progress=[]
if(r/'keeper-progress.jsonl').exists():
 for line in(r/'keeper-progress.jsonl').read_bytes().splitlines(keepends=True):
  if line.endswith(b'\n'):progress.append(json.loads(line))
completed=[x for x in progress if x['event']=='case_complete']
index=len(completed);spec=p['case_specs'][index]if index<len(p['case_specs'])else None
point=None;inspected=0
if spec:
 f=r/(str(index)+'-'+spec['name']+'.jsonl')
 if f.exists():
  with f.open('rb')as stream:
   size=stream.seek(0,2);start=max(0,size-8*1024*1024);stream.seek(start);data=stream.read(8*1024*1024)
  inspected=len(data);lines=data.splitlines(keepends=True)
  if start:lines=lines[1:]
  for line in lines:
   if line.endswith(b'\n')and re.search(rb'"event"\s*:\s*"walk_point"',line[:256]):
    row=json.loads(line);assert type(row['point'])is int and row['point']>=0
    context=spec['start']+row['point']*2048;assert context<=spec['maximum']
    point=dict(point=row['point'],context=context,model_points_observed=row['point']+1,output_tokens=row['output_tokens'],review_pending=True)
release=json.loads((r/'release.json').read_bytes())if(r/'release.json').exists()else None
print(json.dumps(dict(plan_sha256=WANT,supervisor_alive=alive,admission=a,completed_cases=completed,
 current_case=spec['name']if spec else None,last_completed_model_point=point,
 maximum_progress_bytes=8*1024*1024,progress_bytes_inspected=inspected,
 kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()],release=release,
 model_performance_assessed=False,new_GPU_work=False)))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want))
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','/usr/bin/python3 -B -']
r=subprocess.run(ssh,input=code,text=True,capture_output=True,timeout=35)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('frontier-observation-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,metadata_only=True),indent=2)+'\n')
print(r.stdout);print(r.stderr);raise SystemExit(r.returncode)
