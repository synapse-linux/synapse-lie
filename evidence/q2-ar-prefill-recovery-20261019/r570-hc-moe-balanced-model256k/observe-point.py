# SPDX-License-Identifier: MIT
"""Bounded read-only live progress; never interpret a partial point as a result."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_text())
want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
assert want==(H/'window-plan.sha256').read_text().strip()
code=r'''from pathlib import Path
import hashlib,json,signal
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
admission=json.loads((r/'admission.json').read_text())
try:start=int(Path('/proc/'+str(admission['supervisor_pid'])+'/stat').read_text().rsplit(') ',1)[1].split()[19])
except FileNotFoundError:start=None
events=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
completed=[x for x in events if x['event']=='case_complete'];index=len(completed)
spec=SPECS[index]if index<len(SPECS)else None
point=None;size=0
if spec:
 file=r/(str(index)+'-'+spec['name']+'.jsonl')
 if file.exists():
  with file.open('rb')as stream:
   size=stream.seek(0,2);offset=max(0,size-32768);stream.seek(offset);raw=stream.read(32768)
  for line in raw.splitlines(keepends=True)[1 if offset else 0:]:
   if not line.endswith(b'\n'):continue
   try:item=json.loads(line)
   except json.JSONDecodeError:continue
   if item.get('event')=='walk_point':
    point={key:item[key]for key in ['point','prompt_tokens','prefill_tokens','output_tokens','prefill_scope']}
release=json.loads((r/'release.json').read_text())if(r/'release.json').exists()else None
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')
 if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(plan_sha256=WANT,admission=admission,
 supervisor_start_ticks_now=start,supervisor_identity_matches=start==admission['supervisor_start_ticks'],
 completed_cases=completed,current_case=spec['name']if spec else None,last_complete_point=point,
 bounded_tail_bytes=32768,live_output_bytes=size,CPU_mC=cpu,
 kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()],release=release,
 partial_live_observation_only=True,performance_qualified=False)))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want)).replace('SPECS',repr(p['case_specs']))
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,
 text=True,capture_output=True,timeout=40)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('point-observation-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=result.returncode,
 stdout=result.stdout,stderr=result.stderr,metadata_only=True),indent=2)+'\n')
print(result.stdout);print(result.stderr);raise SystemExit(result.returncode)
