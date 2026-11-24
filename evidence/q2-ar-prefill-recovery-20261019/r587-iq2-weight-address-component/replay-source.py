import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(1700);resource.setrlimit(resource.RLIMIT_CPU,(1500,1500));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-iq2-weight-address-20261030-r587')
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
