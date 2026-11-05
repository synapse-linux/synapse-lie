import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-subwave-pairs-ordered-20261105-r741')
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
