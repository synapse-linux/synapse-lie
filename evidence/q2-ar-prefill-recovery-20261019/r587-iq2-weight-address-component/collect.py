# SPDX-License-Identifier: MIT
"""Collect closed metadata and independently replay all retained arrays on CPU."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

assert(H/'actual-window-driver-result.json').exists(),'owned keeper is not terminal'
p=read(H/'window-plan.json');want=sha(H/'window-plan.json')
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
assert sha(H/'external-check.py')==p['external_checker_sha256']
with(H/'metadata.tar.gz').open('xb')as stream:
    result=subprocess.run(ssh+[shlex.join(['nice','-n','10','tar','--hard-dereference','-czf','-','--exclude=arrays.bin.gz','-C',str(Path(remote).parent),p['label']])],stdout=stream,stderr=subprocess.PIPE,timeout=180)
with(H/'metadata-transfer.stderr').open('xb')as f:f.write(result.stderr)
put(H/'metadata-transfer-exit.json',dict(actual_exit_code=result.returncode,raw_arrays_collected=False))
assert result.returncode==0,result.stderr
with tarfile.open(H/'metadata.tar.gz')as archive:
    for member in archive:
        assert member.name==p['label']or member.name.startswith(p['label']+'/')
        assert '..'not in Path(member.name).parts and (member.isfile()or member.isdir())
        assert not member.issym()and not member.islnk()
        archive.extract(member,H,filter='data')
root=H/p['label'];strong,release=read(root/'strong-closure.json'),read(root/'release.json')
assert strong['plan_sha256']==release['plan_sha256']==sha(root/'plan.json')==want
assert release['strong_closure_sha256']==sha(root/'strong-closure.json')and not release['future_grant']
local=0;arrays={}
for name,digest in strong['artifact_hashes'].items():
    if name.endswith('/arrays.bin.gz'):arrays[name]=digest
    else:assert sha(root/name)==digest,name;local+=1
external=subprocess.run(ssh+['python3','-B','-',want],input=(H/'external-check.py').read_bytes(),capture_output=True,timeout=45)
with(H/'external-check.json').open('xb')as f:f.write(external.stdout)
with(H/'external-check.stderr').open('xb')as f:f.write(external.stderr)
put(H/'external-check-exit.json',dict(actual_exit_code=external.returncode))
assert external.returncode==0 and json.loads(external.stdout)['passed'],external.stderr
review=read(root/'independent-review.json')if(root/'independent-review.json').exists()else dict(passed=False)
replayed=False
if review['passed']:
    assert len(arrays)==5
    code='''import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(1700);resource.setrlimit(resource.RLIMIT_CPU,(1500,1500));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path(ROOT)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def temp(signum,frame):
 found=False
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if(hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
   for p in hw.glob('temp*_input'):found=True;assert -20000<int(p.read_text())<=100000,'CPU100Cbound'
 assert found,'CPU sensor absent'
signal.signal(signal.SIGALRM,lambda *x:(_ for _ in ()).throw(TimeoutError('Replay wall bound')))
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1);temp(None,None)
s=json.loads((r/'strong-closure.json').read_text())
for name,digest in s['artifact_hashes'].items():assert sha(r/name)==digest,name
spec=importlib.util.spec_from_file_location('frozen_iq2_replay',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'));saved=json.loads((r/'independent-review.json').read_text())
expected=dict(passed=False,plan_sha256=sha(r/'plan.json'));expected.update(result)
assert saved==expected,'Exact frozen full-array CPUreplay differs'
assert result['complete_mixed_array_pairs']==1740 and set(result['modes'])=={'global32','buffer32'}
for name,digest in s['artifact_hashes'].items():assert sha(r/name)==digest,name
temp(None,None)
print(json.dumps(dict(passed=True,identical_to_frozen_review=True,artifact_hashes_verified=s['artifact_hashes'],artifact_hashes_reverified_after_replay=True,full_array_cpu_replay=result,raw_arrays={name:dict(path=str(r/name),bytes=(r/name).stat().st_size,sha256=digest)for name,digest in s['artifact_hashes'].items()if name.endswith('/arrays.bin.gz')},GPU_used=False)))
'''.replace('ROOT',repr(remote))
    with(H/'replay-source.py').open('x')as f:f.write(code)
    replay=subprocess.run(ssh+['python3 -B -'],input=code.encode(),capture_output=True,timeout=1720)
    with(H/'remote-full-array-replay.json').open('xb')as f:f.write(replay.stdout)
    with(H/'remote-full-array-replay.stderr').open('xb')as f:f.write(replay.stderr)
    put(H/'remote-full-array-replay-exit.json',dict(actual_exit_code=replay.returncode))
    assert replay.returncode==0,replay.stderr
    data=json.loads(replay.stdout);assert data['passed']and data['artifact_hashes_verified']==strong['artifact_hashes']
    replayed=True
launch=read(H/(p['label']+'-launch.json'))
out=dict(passed=strong['passed']and review['passed']and replayed and launch['actual_exit_code']==0,
    local_artifact_hashes_verified=local,artifact_hashes_verified=len(strong['artifact_hashes'])if replayed else local,
    raw_arrays_retained_remote=True,raw_arrays_collected_locally=False,full_array_CPU_replay=replayed,
    actual_launch_exit=launch['actual_exit_code'],external_passed=True,
    strong_sha256=sha(root/'strong-closure.json'),release_sha256=sha(root/'release.json'),
    quality_assessed=False,model_throughput_assessed=False,component_performance_assessed=bool(review['passed']),
    metadata_archive_bytes=(H/'metadata.tar.gz').stat().st_size,metadata_archive_sha256=sha(H/'metadata.tar.gz'),
    raw_archives=arrays,error=strong.get('error'))
put(H/'verification.json',out);print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
