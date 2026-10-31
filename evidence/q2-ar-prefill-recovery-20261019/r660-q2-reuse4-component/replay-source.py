# SPDX-License-Identifier: MIT
"""Independent GPU-masked CPU replay of every remotely retained output array."""
import hashlib,importlib.util,json,os,resource,signal
from pathlib import Path
signal.alarm(700);resource.setrlimit(resource.RLIMIT_CPU,(600,600));os.nice(10)
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',
    OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-reuse4-20261031-r660')
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
peaks={}
def temp(*args):
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        if(hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
            for p in hw.glob('temp*_input'):
                value=int(p.read_text());assert -20000<value<=100000,'CPU temperature limit'
                peaks[str(p)]=max(peaks.get(str(p),value),value)
signal.signal(signal.SIGALRM,lambda *x:(_ for _ in ()).throw(TimeoutError('Replay wall bound')))
signal.signal(signal.SIGVTALRM,temp);signal.setitimer(signal.ITIMER_VIRTUAL,1,1);temp()
strong=json.loads((r/'strong-closure.json').read_bytes())
for name,want in strong['artifact_hashes'].items():assert sha(r/name)==want,name
spec=importlib.util.spec_from_file_location('independent_complete_Q2_CPU_replay',r/'review-q2-reuse4-window.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.check(r,sha(r/'plan.json'));saved=json.loads((r/'independent-review.json').read_bytes())
assert result==saved,'Independent replay differs from frozen review'
assert result['complete_array_pairs']==33 and result['fp64_witnesses']==1056
assert result['changed_input_graph_replays']==3 and result['complete_loaded_image_roles']==2
assert result['graph_dependency_edges']==1 and result['changed_descriptor_graph_replays']==3
for name,want in strong['artifact_hashes'].items():assert sha(r/name)==want,name
temp()
print(json.dumps(dict(passed=True,GPU_used=False,actual_CPU_replay=True,
    saved_review_exactly_reproduced=True,saved_artifact_hashes_reverified_after_replay=True,
    artifact_hashes_verified=len(strong['artifact_hashes']),all_artifact_hashes=strong['artifact_hashes'],
    complete_array_pairs=33,fp64_witnesses=1056,changed_input_graph_replays=3,
    complete_loaded_image_roles=2,changed_descriptor_graph_replays=3,CPU_peaks_mC=peaks,full_array_cpu_replay=result,
    original_frozen_review_exit=strong['independent_review_exit_code'],future_grant=False)))
