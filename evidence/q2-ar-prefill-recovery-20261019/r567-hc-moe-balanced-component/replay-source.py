import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-moe-balanced-20261029-r567')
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
spec=importlib.util.spec_from_file_location('replay',r/'review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'))
saved=json.loads((r/'independent-review.json').read_text())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert saved['exact_parent_array_pairs']==96 and len(saved['fp64_witnesses'])==12
assert sum(r['witness_values'] for r in saved['fp64_witnesses'])==737856
assert saved['changed_input_graph_replays']==3 and saved['timed_complete_array_checks']==32
assert saved['actual_loaded_images_exact'] and saved['shared_parent_candidate_image']
assert saved['graph_argument_values_checked']==32 and saved['graph_pointer_values_checked']==22
assert len(saved['paired_change_percent'])==6
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name

temp(None,None)
print(json.dumps({'passed':True,'identical_to_frozen_review':True,'artifact_hashes_verified':s['artifact_hashes'],'artifact_hashes_reverified_after_replay':True,'full_array_cpu_replay':result,'raw_arrays_paths':{n:str(r/n)for n in ['arrays.bin.gz']},'raw_arrays_bytes':{n:(r/n).stat().st_size for n in ['arrays.bin.gz']},'GPU_used':False}))
