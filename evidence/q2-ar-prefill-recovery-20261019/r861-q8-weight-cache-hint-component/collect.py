# SPDX-License-Identifier: MIT
"""Collect closed metadata and replay every retained raw/numerical byte on CPU."""
import hashlib,json,shlex,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
assert (H/'actual-window-driver-result.json').exists(),'Keeper has not terminated'
p=json.loads((H/'window-plan.json').read_bytes())
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
with (H/'metadata.tar.gz').open('xb') as output:
    subprocess.run(ssh+[shlex.join(['tar','-czf','-','--exclude=arrays.bin.gz','--exclude=*/arrays.bin.gz',
        '-C',str(Path(remote).parent),p['label']])],stdout=output,check=True,timeout=120)
with tarfile.open(H/'metadata.tar.gz') as archive:
    members=archive.getmembers();assert len(members)<1000
    assert sum(x.size for x in members)<128*1024**2
    assert all((x.isdir()or x.isfile())and not x.name.startswith('/')and '..'not in Path(x.name).parts and Path(x.name).parts[0]==p['label']for x in members)
    assert len({x.name for x in members})==len(members)
    assert not(H/p['label']).exists()
    archive.extractall(H,filter='data')
root=H/p['label'];s=json.loads((root/'strong-closure.json').read_bytes())
assert s['plan_sha256']==sha(root/'plan.json')==sha(H/'window-plan.json')
assert json.loads((root/'release.json').read_bytes())['strong_closure_sha256']==sha(root/'strong-closure.json')
local=0
for name,want in s['artifact_hashes'].items():
    if Path(name).name!='arrays.bin.gz':assert sha(root/name)==want,name;local+=1
external=subprocess.run(ssh+['python3 -B - '+sha(H/'window-plan.json')],input=(H/'external-check.py').read_bytes(),capture_output=True,timeout=40)
(H/'external-check.json').write_bytes(external.stdout);(H/'external-check.stderr').write_bytes(external.stderr)
(H/'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=external.returncode))+'\n')
assert external.returncode==0 and json.loads(external.stdout)['passed']
review=json.loads((root/'independent-review.json').read_bytes()) if (root/'independent-review.json').exists() else dict(passed=False)
replayed=False
if review['passed']:
    code='''import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path(ROOT)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def temp(signum,frame):
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if (hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
   for p in hw.glob('temp*_input'):assert int(p.read_text())<=100000,'CPU temperature limit'
signal.signal(signal.SIGALRM,lambda*x:(_ for _ in()).throw(TimeoutError('Replay wall bound')))
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1);temp(None,None)
s=json.loads((r/'strong-closure.json').read_bytes())
for n,w in s['artifact_hashes'].items():assert sha(r/n)==w,n
spec=importlib.util.spec_from_file_location('replay',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'));saved=json.loads((r/'independent-review.json').read_bytes())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert result['full_output_pairs']==103 and result['case_results']['numerical']['fp64_witnesses']==76
for name in ('numerical',):
 q=result['case_results'][name]
 assert q['full_output_pairs']==103 and q['fp64_witnesses']==76 and set(q['timing'])=={'16384','13312'} and all(len(v['all_pairs'])==14 and v['measured_pairs']==12 for v in q['timing'].values())
for n,w in s['artifact_hashes'].items():assert sha(r/n)==w,n
temp(None,None)
paths={name:str(r/name/'arrays.bin.gz')for name in ('numerical',)}
print(json.dumps(dict(passed=True,GPU_used=False,identical_to_frozen_review=True,artifact_hashes_verified=s['artifact_hashes'],artifact_hashes_reverified_after_replay=True,full_array_cpu_replay=result,raw_arrays_paths=paths,raw_arrays_bytes={k:Path(v).stat().st_size for k,v in paths.items()})))
'''.replace('ROOT',repr(remote))
    (H/'replay-source.py').write_text(code)
    replay=subprocess.run(ssh+['python3 -B -'],input=code.encode(),capture_output=True,timeout=720)
    (H/'remote-full-array-replay.json').write_bytes(replay.stdout);(H/'remote-full-array-replay.stderr').write_bytes(replay.stderr)
    (H/'remote-full-array-replay-exit.json').write_text(json.dumps(dict(actual_exit_code=replay.returncode))+'\n')
    assert replay.returncode==0,replay.stderr.decode()
    result=json.loads(replay.stdout);assert result['passed'] and result['artifact_hashes_verified']==s['artifact_hashes'];replayed=True
launch=json.loads((H/(p['label']+'-launch.json')).read_bytes())
result=dict(passed=s['passed'] and review['passed'] and replayed and launch['actual_exit_code']==0,
    local_artifact_hashes_verified=local,artifact_hashes_verified=len(s['artifact_hashes']) if replayed else local,
    raw_arrays_retained_remote=True,raw_arrays_collected_locally=False,full_array_CPU_replay=replayed,
    actual_launch_exit=launch['actual_exit_code'],external_passed=True,strong_sha256=sha(root/'strong-closure.json'),
    release_sha256=sha(root/'release.json'),quality_assessed=False,performance_assessed=False,
    operator_performance_assessed=bool(review.get('operator_performance_assessed',False)),error=s.get('error'))
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
