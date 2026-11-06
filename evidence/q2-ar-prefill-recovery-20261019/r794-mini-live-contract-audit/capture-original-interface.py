# SPDX-License-Identifier: MIT
"""Read only pinned original interfaces/config of the running R792 task."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
M=ROOT/'evidence/halo-q2-mini-nothink-mtp-20261106-r792'
p=json.loads((M/'window-plan.json').read_bytes());want=hashlib.sha256((M/'window-plan.json').read_bytes()).hexdigest()
source=r'''import hashlib,json
from pathlib import Path
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
raw=(r/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==WANT
p=json.loads(raw);source=Path(p['harbor_original_source_root']);files={}
for name,digest in p['harbor_original_sources'].items():
 f=source/name;assert f.stat().st_size<1024**2
 content=f.read_bytes();assert hashlib.sha256(content).hexdigest()==digest
 files['harbor/'+name]=content.decode()
f=r/'q2/benchmark/terminal_bench.py';content=f.read_bytes()
assert hashlib.sha256(content).hexdigest()==p['benchmark_source_manifest']['files']['terminal_bench.py']
files['mini/terminal_bench.py']=content.decode()
config=r/'q2/benchmark/.runner/configs'/(p['evaluation']['jobs'][0]['job_name']+'.json')
assert config.stat().st_size<1024**2;raw=config.read_bytes()
agent=r/'q2/benchmark/jobs'/p['evaluation']['jobs'][0]['job_name']
metadata=[]
for f in agent.rglob('*'):
 if f.is_file():metadata.append(dict(path=str(f.relative_to(agent)),bytes=f.stat().st_size))
 assert len(metadata)<1000
print(json.dumps(dict(files=files,original_config=json.loads(raw),config_sha256=hashlib.sha256(raw).hexdigest(),task_files=metadata)))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want))
compile(source,'original-interface-read','exec')
command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(command,input=source.encode(),capture_output=True,timeout=45)
(H/'read-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stderr=r.stderr.decode(),read_only=True,new_GPU_work=False))+'\n')
assert r.returncode==0,r.stderr.decode();d=json.loads(r.stdout)
raw=H/'original-read-only';raw.mkdir(exist_ok=False)
for name,content in d.pop('files').items():
 f=raw/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(content)
(H/'original-config.json').write_text(json.dumps(d.pop('original_config'),indent=2)+'\n')
(H/'capture-manifest.json').write_text(json.dumps(dict(passed=True,plan_sha256=want,read_only=True,new_GPU_work=False,
 source_sha256={str(f.relative_to(raw)):hashlib.sha256(f.read_bytes()).hexdigest()for f in raw.rglob('*.py')},**d),indent=2)+'\n')
print(json.dumps(dict(passed=True,pinned_sources=6,task_files=len(d['task_files']),read_only=True,GPU_used=False)))
