# SPDX-License-Identifier: MIT
"""Bounded read-only live observation; never restarts or terminates a workload."""
import hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''import datetime,hashlib,json,signal
from pathlib import Path
signal.alarm(25)
r=Path(ROOT);want=WANT
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
p=json.loads((r/'plan.json').read_bytes());admission=json.loads((r/'admission.json').read_bytes())
def identity(pid):
 try:
  fields=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
  return dict(pid=int(pid),state=fields[0],ppid=int(fields[1]),group=int(fields[2]),start_ticks=int(fields[19]))
 except (FileNotFoundError,ProcessLookupError):return None
keeper=identity(admission['supervisor_pid']);live=keeper is not None and keeper['start_ticks']==admission['supervisor_start_ticks']and keeper['state']!='Z'
gpu=[]
for name in sorted(x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()):
 row=identity(name);chain=[];cur=row
 while cur and len(chain)<16:
  chain.append(cur)
  if cur['pid']==admission['supervisor_pid']:break
  if cur['ppid']==cur['pid']:break
  cur=identity(cur['ppid'])
 gpu.append(dict(identity=row,owned_by_keeper=bool(chain and chain[-1]['pid']==admission['supervisor_pid']),ancestry=chain))
progress=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
exits={x.name:json.loads(x.read_bytes())for x in sorted(r.glob('*-exit.json'))}
points={}
for file in sorted(r.glob('[0-9]-*.jsonl')):
 with file.open('rb')as f:
  f.seek(0,2);size=f.tell();f.seek(max(0,size-8192));lines=f.read().splitlines()
 records=[]
 for line in lines:
  try:record=json.loads(line)
  except (ValueError,UnicodeError):continue
  if record.get('event')in ('walk_point','sample','complete'):records.append({k:v for k,v in record.items()if k not in ['output_ids','physical_ids','native_output_ids']})
 points[file.name]=dict(bytes=size,last_records=records[-2:])
scans=[]
for folder in Path('/sys/class/hwmon').glob('hwmon*'):
 if(folder/'name').exists()and(folder/'name').read_text().strip()in ['k10temp','amdgpu']:
  for file in folder.glob('temp*_input'):scans.append(dict(sensor=(folder/'name').read_text().strip()+'/'+file.name,C=int(file.read_text())/1000))
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=want,admission=admission,keeper_live_now=live,keeper=keeper,kfd=gpu,progress=progress,case_exits=exits,walk_points=points,temperatures=scans,release_present=(r/'release.json').exists(),read_only=True)))
'''.replace('ROOT',repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label'])).replace('WANT',repr(want))
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=40)
if r.returncode:sys.stderr.buffer.write(r.stderr);raise SystemExit(r.returncode)
record=json.loads(r.stdout);index=sum(1 for _ in H.glob('live-observation-*.json'))+1
(H/('live-observation-'+str(index).zfill(3)+'.json')).write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
