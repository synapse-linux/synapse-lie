# SPDX-License-Identifier: MIT
"""Collect the closed instrument run, then replay all saved arrays on CPU."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

H=Path(__file__).resolve().parent
assert (H/'actual-window-driver-result.json').exists(), 'keeper has not terminated'
plan=json.loads((H/'window-plan.json').read_text())
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+plan['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

with (H/'metadata.tar.gz').open('xb') as stream:
    subprocess.run(ssh+[shlex.join(['tar','-czf','-','--exclude=arrays.bin.gz','-C',str(Path(remote).parent),plan['label']])],stdout=stream,check=True,timeout=120)
with tarfile.open(H/'metadata.tar.gz')as archive:archive.extractall(H,filter='data')
root=H/plan['label'];strong=json.loads((root/'strong-closure.json').read_text())
assert strong['plan_sha256']==sha(H/'window-plan.json')==sha(root/'plan.json')
assert json.loads((root/'release.json').read_text())['strong_closure_sha256']==sha(root/'strong-closure.json')
local=0
for name,want in strong['artifact_hashes'].items():
    if name not in {case+'/arrays.bin.gz'for case in plan['cases']}:assert sha(root/name)==want,name;local+=1
external=subprocess.run(ssh+['python3 -B -'],input=(H/'external-check.py').read_bytes(),capture_output=True,timeout=40)
(H/'external-check.json').write_bytes(external.stdout);(H/'external-check.stderr').write_bytes(external.stderr)
(H/'external-check-exit.json').write_text(json.dumps({'actual_exit_code':external.returncode})+'\n')
assert external.returncode==0 and json.loads(external.stdout)['passed']
assert json.loads(external.stdout)['registry_tail']['strong_closure_sha256']==sha(root/'strong-closure.json')
review=json.loads((root/'independent-review.json').read_text()) if (root/'independent-review.json').exists() else {'passed':False}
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
  if (hw/'name').exists() and (hw/'name').read_text().strip()=='k10temp':
   for p in hw.glob('temp*_input'):assert int(p.read_text())<=100000,'CPU temperature limit'
signal.signal(signal.SIGALRM,lambda *x:(_ for _ in ()).throw(TimeoutError('Replay wall bound')))
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1)
temp(None,None)
s=json.loads((r/'strong-closure.json').read_text())
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name
spec=importlib.util.spec_from_file_location('replay',r/'review-hc-down-packed-window.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'))
saved=json.loads((r/'independent-review.json').read_text())
assert all(saved.get(k)==v for k,v in result.items()),'Replay differs'
assert saved['complete_array_pairs']==240 and saved['explicit_selected_shape_array_pairs']==208
assert saved['separately_labelled_native_fallback_array_pairs']==32 and saved['fp64_witnesses']==432
assert saved['timed_complete_arrays']==336 and saved['actual_native_matched_and_wide_module_bound']
for comparison in saved['comparisons']:
 value=comparison['component']
 assert value['full_array_pairs']==120 and value['private_candidate_array_pairs']==104
 assert value['native_fallback_array_pairs']==16 and value['timed_complete_arrays']==168
 assert value['graph']['explicit_arguments']==32 and value['graph']['kernel_nodes']==8
 assert len(value['timing']['pairs'])==14 and value['conditioning']['graph_replays_per_arm']==64
for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name


temp(None,None)
print(json.dumps({'passed':True,'identical_to_frozen_review':True,'artifact_hashes_verified':s['artifact_hashes'],'full_array_cpu_replay':result,'raw_arrays':{case:dict(path=str(r/case/'arrays.bin.gz'),bytes=(r/case/'arrays.bin.gz').stat().st_size,sha256=sha(r/case/'arrays.bin.gz'))for case in json.loads((r/'plan.json').read_text())['cases']},'GPU_used':False}))
'''.replace('ROOT',repr(remote))
    (H/'replay-source.py').write_text(code)
    replay=subprocess.run(ssh+['python3 -B -'],input=code.encode(),capture_output=True,timeout=720)
    (H/'remote-full-array-replay.json').write_bytes(replay.stdout)
    (H/'remote-full-array-replay.stderr').write_bytes(replay.stderr)
    (H/'remote-full-array-replay-exit.json').write_text(json.dumps({'actual_exit_code':replay.returncode})+'\n')
    assert replay.returncode==0,replay.stderr.decode()
    data=json.loads(replay.stdout);assert data['passed'] and data['artifact_hashes_verified']==strong['artifact_hashes']
    replayed=True
launch=json.loads((H/(plan['label']+'-launch.json')).read_text())
result={'passed':strong['passed'] and review['passed'] and replayed and launch['actual_exit_code']==0,
    'local_artifact_hashes_verified':local,'artifact_hashes_verified':len(strong['artifact_hashes'])if replayed else local,
    'raw_arrays_retained_remote':True,'raw_arrays_collected_locally':False,'full_array_CPU_replay':replayed,
    'actual_launch_exit':launch['actual_exit_code'],'external_passed':True,
    'strong_sha256':sha(root/'strong-closure.json'),'release_sha256':sha(root/'release.json'),
    'quality_assessed':False,'performance_assessed':False,
    'operator_performance_assessed':bool(review.get('passed')),'error':strong.get('error')}
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
