# SPDX-License-Identifier: MIT
"""Read existing benchmark/server state; no GPU admission, stage or model load."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
OLD = H.parent / 'halo-q2-selected-terminal-mini-20261020-r2'
old = json.loads((OLD / 'window-plan.json').read_bytes())
remote = r'''import datetime,hashlib,json,os,subprocess
from pathlib import Path
p=IDENTITY
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
source=Path(p['benchmark_source'])
matched=[];missing=[];changed=[]
for name,want in p['benchmark_source_manifest']['files'].items():
 path=source/name
 if not path.is_file():missing.append(name)
 elif sha(path)!=want:changed.append(name)
 else:matched.append(name)
harbor=Path(p['harbor_original_source_root'])
harbor_checks={name:dict(exists=(harbor/name).is_file(),expected=want,actual=sha(harbor/name) if (harbor/name).is_file() else None) for name,want in p['harbor_original_sources'].items()}
binary=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-cu-normal-build-20261105-r757/workspace/build/model/synapse-lie-server')
env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',LITELLM_LOCAL_MODEL_COST_MAP='True',DO_NOT_TRACK='true')
env.pop('PYTHONPATH',None)
commands=[]
for name,args in [
 ('server-help',[str(binary),'--help']),
 ('server-build-info',[str(binary),'--build-info']),
 ('mini-run-help',[p['harbor_python'],'-B',str(source/'terminal_bench.py'),'run','--help']),
 ('mini-doctor-help',[p['harbor_python'],'-B',str(source/'terminal_bench.py'),'doctor','--help']),
 ('docker-info',['docker','info','--format','{{json .ServerVersion}}'])]:
 try:
  r=subprocess.run(args,env=env,cwd=source,capture_output=True,text=True,timeout=30)
  commands.append(dict(name=name,argv=args,actual_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr))
 except Exception as error:commands.append(dict(name=name,argv=args,error=repr(error)))
files={name:(source/name).read_text() for name in ('terminal_bench.py','suite_manifest.py','results.py') if (source/name).is_file()}
print(json.dumps(dict(observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 benchmark_source=str(source),matched_benchmark_files=len(matched),missing_benchmark_files=missing,
 changed_benchmark_files=changed,harbor_checks=harbor_checks,
 server_path=str(binary),server_sha256=sha(binary) if binary.is_file() else None,
 original_sources=files,commands=commands,GPU_used=False,staged=False,model_loaded=False)))
'''.replace('IDENTITY', repr(old))
command = ['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(command,input=remote.encode(),capture_output=True,timeout=180)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
prefix = H / ('preparation-read-' + stamp)
prefix.with_suffix('.json').write_bytes(result.stdout)
prefix.with_suffix('.stderr').write_bytes(result.stderr)
prefix.with_suffix('.exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),read_only=True,
    GPU_used=False,staged=False,model_loaded=False))+'\n')
assert result.returncode==0, result.stderr.decode(errors='replace')
data=json.loads(result.stdout)
print(json.dumps({key:value for key,value in data.items()if key!='original_sources'},indent=2))
