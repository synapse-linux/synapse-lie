import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-panel-native-20261029-r563')
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def temp(signum,frame):
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if (hw/'name').exists() and (hw/'name').read_text().strip()=='k10temp':
   for p in hw.glob('temp*_input'):assert int(p.read_text())<=100000,'CPU temperature limit'
signal.signal(signal.SIGALRM,lambda *x:(_ for _ in ()).throw(TimeoutError('Replay wall bound')))
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1)
temp(None,None)
s=json.loads((r/'strong-closure.json').read_text())
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name
spec=importlib.util.spec_from_file_location('replay',r/'review-q2-panel-native.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'))
saved=json.loads((r/'independent-review.json').read_text())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert saved['full_array_pairs']==729 and saved['FP64_witnesses']==4560
assert saved['timed_full_array_pairs']==672 and saved['source_patches']==3
assert saved['full_loaded_storage_exact'] and saved['complete_loaded_images']==3
assert saved['nodes']==99 and saved['actual_arguments']==1374
assert len(saved['timing']['samples'])==14
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name

temp(None,None)
print(json.dumps({'passed':True,'identical_to_frozen_review':True,'artifact_hashes_verified':s['artifact_hashes'],'artifact_hashes_reverified_after_replay':True,'full_array_cpu_replay':result,'raw_arrays_paths':{n:str(r/n)for n in ['arrays.bin.gz']},'raw_arrays_bytes':{n:(r/n).stat().st_size for n in ['arrays.bin.gz']},'GPU_used':False}))
