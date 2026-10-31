import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(180);resource.setrlimit(resource.RLIMIT_CPU,(120,120));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-current-iq2-route-capture-20261031-r670')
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
assert result['metadata_events']==48 and result['independent_Python_and_original_C17_replay']
for n,w in s['artifact_hashes'].items():assert sha(r/n)==w,n
temp();print(json.dumps(dict(passed=True,GPU_used=False,identical_to_frozen_review=True,artifact_hashes_verified=s['artifact_hashes'],artifact_hashes_reverified_after_replay=True,review=result)))
