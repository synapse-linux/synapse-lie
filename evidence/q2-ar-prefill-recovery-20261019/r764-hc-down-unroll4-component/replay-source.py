import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-down-unroll4-20261105-r764')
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
spec=importlib.util.spec_from_file_location('replay',r/'review-hc-down-unroll4-window.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'))
saved=json.loads((r/'independent-review.json').read_text())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert saved['complete_array_pairs']==120 and saved['explicit_selected_shape_array_pairs']==104
assert saved['separately_labelled_native_fallback_array_pairs']==16 and saved['fp64_witnesses']==216
assert saved['timed_complete_arrays']==168 and saved['actual_native_control_and_unroll_module_bound']
value=saved['component']
assert value['full_array_pairs']==120 and value['private_candidate_array_pairs']==104
assert value['native_fallback_array_pairs']==16 and value['timed_complete_arrays']==168
assert value['graph']['explicit_arguments']==32 and value['graph']['kernel_nodes']==8
assert len(value['timing']['pairs'])==14 and value['conditioning']['graph_replays_per_arm']==64


for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name

temp(None,None)
print(json.dumps({'passed':True,'identical_to_frozen_review':True,'artifact_hashes_verified':s['artifact_hashes'],'full_array_cpu_replay':result,'raw_arrays':{case:dict(path=str(r/case/'arrays.bin.gz'),bytes=(r/case/'arrays.bin.gz').stat().st_size,sha256=sha(r/case/'arrays.bin.gz'))for case in json.loads((r/'plan.json').read_text())['cases']},'GPU_used':False}))
