# SPDX-License-Identifier: MIT
"""Read the already-terminal first task only; never collect/close the live suite."""
import base64,datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
source=r'''import base64,datetime,hashlib,json
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
raw=(r/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
p=json.loads(raw);assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
s=json.loads((r/'q2/session.json').read_bytes());first=s['task_results'][0]
assert first['task']==p['evaluation']['jobs'][0]['task']and type(first['passed'])is bool
j=r/'q2/benchmark/jobs'/p['evaluation']['jobs'][0]['job_name'];files=[];total=0
for f in sorted(j.rglob('*')):
 if not f.is_file()or f.name not in ('trajectory.json','result.json','trial.log','agent.log'):continue
 assert not f.is_symlink()and f.resolve().is_relative_to(j.resolve())and f.stat().st_size<=8*1024**2
 data=f.read_bytes();total+=len(data);assert total<=24*1024**2
 files.append(dict(path=str(f.relative_to(j)),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),base64=base64.b64encode(data).decode()))
assert files and any(x['path'].endswith('/agent/trajectory.json')for x in files)
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),first_task=first,
 files=files,read_only=True,new_GPU_work=False,new_task=False,full_suite_collected=False,release_performed=False)))
'''.replace('LABEL',repr(H.name)).replace('WANT',repr(want))
command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(command,input=source.encode(),capture_output=True,timeout=45)
if r.returncode:
 print(r.stderr.decode());raise SystemExit(r.returncode)
d=json.loads(r.stdout);stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
destination=H/('first-task-terminal-'+stamp);destination.mkdir()
for entry in d['files']:
 data=base64.b64decode(entry.pop('base64'),validate=True);assert len(data)==entry['bytes']and hashlib.sha256(data).hexdigest()==entry['sha256']
 relative=Path(entry['path']);assert not relative.is_absolute()and'..'not in relative.parts
 path=destination/'original'/relative;path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('xb')as f:f.write(data)
d['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();d['actual_exit_code']=r.returncode
d['task_receipt_sha256']=hashlib.sha256(json.dumps(d['first_task'],sort_keys=True).encode()).hexdigest()
with(destination/'partial-read-receipt.json').open('x')as f:json.dump(d,f,indent=2);f.write('\n')
print(json.dumps(dict(directory=str(destination),first_task=d['first_task']['task'],passed=d['first_task']['passed'],files=len(d['files']),read_only=True,full_suite_collected=False)))
