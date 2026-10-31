import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-output-fixed-20261031-r683')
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
spec=importlib.util.spec_from_file_location('replay',r/'review-output-fixed-window.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'))
saved=json.loads((r/'independent-review.json').read_text())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert saved['complete_array_pairs']==252 and saved['private_shape_array_pairs']==162
assert saved['native_fallback_array_pairs']==90 and saved['FP64_witnesses']==4032
assert saved['actual_graphs']==9 and saved['actual_graph_arguments']==144
for i,comparison in enumerate(saved['comparisons']):
 value=comparison['component']
 assert value['full_array_pairs']==84 and value['private_shape_array_pairs']==54
 assert value['native_fallback_array_pairs']==30 and value['FP64']['FP64_samples']==1344
 assert sum(x['argument_values'] for x in value['actual_graphs'])==[60,24,60][i]
 assert len(value['timing']['pairs'])==14 and value['timing']['conditioning_calls_per_arm']==192
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name


temp(None,None)
print(json.dumps({'passed':True,'identical_to_frozen_review':True,'artifact_hashes_verified':s['artifact_hashes'],'full_array_cpu_replay':result,'raw_arrays':{case:dict(path=str(r/case/'arrays.bin.gz'),bytes=(r/case/'arrays.bin.gz').stat().st_size,sha256=sha(r/case/'arrays.bin.gz'))for case in json.loads((r/'plan.json').read_text())['cases']},'GPU_used':False}))
