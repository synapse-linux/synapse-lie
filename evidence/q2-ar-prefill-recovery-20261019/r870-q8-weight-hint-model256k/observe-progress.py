# SPDX-License-Identifier: MIT
"""Read only bounded numeric progress from the one existing canonical run."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
raw = (H / 'window-plan.json').read_bytes()
p = json.loads(raw)
want = hashlib.sha256(raw).hexdigest()
source = r'''import datetime,hashlib,json
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
p=json.loads((r/'plan.json').read_bytes());a=json.loads((r/'admission.json').read_bytes())
assert a['plan_sha256']==WANT
proc=Path('/proc',str(a['supervisor_pid']),'stat');live=False
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 live=fields[0]not in('Z','X')and int(fields[19])==a['supervisor_start_ticks']
rows=[]
for i,spec in enumerate(p['case_specs']):
 stem=str(i)+'-'+spec['name'];f=r/(stem+'.jsonl');last=None
 if f.exists():
  with f.open('rb')as stream:
   stream.seek(0,2);size=stream.tell();offset=max(0,size-65536);stream.seek(offset);lines=stream.read(65536).splitlines()
  if offset:lines=lines[1:]
  for line in lines:
   try:v=json.loads(line)
   except (json.JSONDecodeError,UnicodeDecodeError):continue
   if v.get('event')=='walk_point':
    assert type(v['prompt_tokens'])is int and v['prompt_tokens']in p['depths']
    last=v['prompt_tokens']
 item=dict(case=spec['name'],warmup=spec['warmup'],started=f.exists(),last_complete_context_in_bounded_tail=last)
 ex=r/(stem+'-exit.json')
 if ex.exists():
  result=json.loads(ex.read_bytes());item.update(actual_exit_code=result['actual_exit_code'],model_exit_code=result['model_exit_code'])
 rows.append(item)
sensors={}
for d in Path('/sys/class/hwmon').glob('hwmon*'):
 if(d/'name').exists()and(d/'name').read_text().strip()in('k10temp','amdgpu'):
  for t in d.glob('temp*_input'):sensors[(d/'name').read_text().strip()+'/'+t.name]=int(t.read_text())/1000
print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),keeper_live=live,
 keeper_pid=a['supervisor_pid'],keeper_start_ticks=a['supervisor_start_ticks'],cases=rows,
 sensors_c=sensors,released=(r/'release.json').exists(),tail_bytes_per_file=65536,
 missing_point_in_tail_does_not_establish_idle=True,performance_assessed=False,new_GPU_work=False)))
'''.replace('LABEL', repr(p['label'])).replace('WANT', repr(want))
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=source.encode(), capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
record = dict(actual_exit_code=result.returncode, stdout=result.stdout.decode(errors='replace'),
    stderr=result.stderr.decode(errors='replace'), plan_sha256=want,
    reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    remote_read_only=True, new_model_or_profile_request=False)
with (H / ('progress-' + stamp + '.json')).open('x') as out:
    json.dump(record, out, indent=2)
    out.write('\n')
print(json.dumps(record))
raise SystemExit(result.returncode)
