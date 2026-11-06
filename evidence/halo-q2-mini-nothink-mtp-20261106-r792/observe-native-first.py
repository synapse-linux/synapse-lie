# SPDX-License-Identifier: MIT
"""Read-only native first-task file inventory; no task restart or workload."""
from pathlib import Path
import datetime,hashlib,json,subprocess
H=Path(__file__).resolve().parent
want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
source=r'''import json,hashlib,datetime
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
raw=(r/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
p=json.loads(raw);j=r/'q2/benchmark/jobs'/p['evaluation']['jobs'][0]['job_name']
out=dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task=p['evaluation']['jobs'][0]['task'],files=[])
for f in j.rglob('*'):
    if not f.is_file() or f.name not in ('trajectory.json','result.json','trial.log','agent.log'):continue
    row=dict(path=str(f.relative_to(j)),bytes=f.stat().st_size)
    if f.name=='trajectory.json' and f.stat().st_size<=8*1024**2:
        raw=f.read_bytes();d=json.loads(raw);row['sha256']=hashlib.sha256(raw).hexdigest();row['root_type']=type(d).__name__
        if isinstance(d,dict):
            row['keys']=list(d);row['list_fields']={k:len(v) for k,v in d.items() if isinstance(v,list)}
            steps=d.get('steps',[])
            if steps:
                row['last_step_keys']=list(steps[-1]);row['last_step_types']={k:type(v).__name__ for k,v in steps[-1].items()}
    out['files'].append(row)
print(json.dumps(out))
'''.replace('LABEL',repr(H.name)).replace('WANT',repr(want))
compile(source,'remote-read-only-native','exec')
c=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(c,input=source.encode(),capture_output=True,timeout=40)
receipt=dict(actual_exit_code=r.returncode,stderr=r.stderr.decode(),read_only=True,new_GPU_work=False)
if r.returncode==0:receipt['observed']=json.loads(r.stdout)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
with(H/('native-first-task-'+stamp+'.json')).open('x')as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(receipt,indent=2))
raise SystemExit(r.returncode)
