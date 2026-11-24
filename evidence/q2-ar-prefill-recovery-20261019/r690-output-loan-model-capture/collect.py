# SPDX-License-Identifier: MIT
"""Collect actual diagnostic bytes and replay the frozen review after release."""
import hashlib,json,shlex,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
driver=read(H/'actual-window-driver-result.json')
assert not driver['timeout']and driver['error']is None
p=read(H/'window-plan.json');want=sha(H/'window-plan.json')
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
with(H/'metadata.tar.gz').open('xb')as out:
    subprocess.run(ssh+[shlex.join(['tar','-czf','-','-C',str(Path(remote).parent),p['label']])],stdout=out,check=True,timeout=120)
with tarfile.open(H/'metadata.tar.gz')as archive:archive.extractall(H,filter='data')
root=H/p['label'];s=read(root/'strong-closure.json');release=read(root/'release.json')
assert s['plan_sha256']==release['plan_sha256']==sha(root/'plan.json')==want
assert release['strong_closure_sha256']==sha(root/'strong-closure.json')
for n,w in s['artifact_hashes'].items():assert sha(root/n)==w,n
ex=subprocess.run(ssh+['python3 -B - '+want],input=(H/'external-check.py').read_bytes(),capture_output=True,timeout=40)
(H/'external-check.json').write_bytes(ex.stdout);(H/'external-check.stderr').write_bytes(ex.stderr)
(H/'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=ex.returncode))+'\n')
assert ex.returncode==0 and read(H/'external-check.json')['passed']
review=read(root/'independent-review.json')if(root/'independent-review.json').exists()else dict(passed=False)
replayed=False
if review['passed']:
    code='''import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(180);resource.setrlimit(resource.RLIMIT_CPU,(120,120));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path(ROOT)
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def temp(*args):
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if(hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
   for f in hw.glob('temp*_input'):assert int(f.read_text())<=100000
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1);temp()
s=json.loads((r/'strong-closure.json').read_bytes())
for n,w in s['artifact_hashes'].items():assert sha(r/n)==w,n
spec=importlib.util.spec_from_file_location('replay',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'));saved=json.loads((r/'independent-review.json').read_bytes())
assert all(saved.get(k)==v for k,v in result.items())
assert result['metadata_events']==72 and result['independent_C17_formatter_and_Python_reader']
for n,w in s['artifact_hashes'].items():assert sha(r/n)==w,n
temp();print(json.dumps(dict(passed=True,GPU_used=False,identical_to_frozen_review=True,artifact_hashes_verified=s['artifact_hashes'],artifact_hashes_reverified_after_replay=True,review=result)))
'''.replace('ROOT',repr(remote))
    (H/'replay-source.py').write_text(code)
    replay=subprocess.run(ssh+['python3 -B -'],input=code.encode(),capture_output=True,timeout=200)
    (H/'independent-exact-CPU-replay.json').write_bytes(replay.stdout)
    (H/'independent-exact-CPU-replay.stderr').write_bytes(replay.stderr)
    (H/'independent-exact-CPU-replay-exit.json').write_text(json.dumps(dict(actual_exit_code=replay.returncode))+'\n')
    assert replay.returncode==0,replay.stderr.decode()
    assert read(H/'independent-exact-CPU-replay.json')['artifact_hashes_verified']==s['artifact_hashes'];replayed=True
launch=read(H/(p['label']+'-launch.json'))
result=dict(passed=s['passed']and release['passed']and review['passed']and replayed and launch['actual_exit_code']==driver['actual_child_exit_code']==0,
    artifact_hashes_verified=len(s['artifact_hashes']),exact_CPU_replay=replayed,actual_launch_exit=launch['actual_exit_code'],
    external_passed=True,strong_sha256=sha(root/'strong-closure.json'),release_sha256=sha(root/'release.json'),
    actual_current_output_loan_capture=review['passed'],metadata_events=review.get('metadata_events',0),
    quality_assessed=False,performance_assessed=False,normal_default_changed=False,error=s.get('error'))
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
