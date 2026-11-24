# SPDX-License-Identifier: MIT
"""Read only the two closed profile proofs of the already-running R641 scope."""
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
remote = r'''import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-wave-model256k-20261031-r641')
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(r/'plan.json')
assert sha(r/'plan.json')=='31833237c25814466923be1769fcf8312034e4464a07e0f64d62bed46a311932'
profiles=[];inputs={}
fields=('candidate','actual_prefill_chunks','target_calls','target_durations_ns','prefill_durations_ns','prefill_counts','prefill')
for i in [0,1]:
 stem=str(i)+'-'+plan['case_specs'][i]['name']
 proof=r/(stem+'-case-review.json');end=r/(stem+'-exit.json')
 e=read(end);assert e['actual_exit_code']==e['model_exit_code']==e['independent_case_review_exit']==0
 q=read(proof);assert q['candidate']is bool(i) and q['actual_prefill_chunks']==128 and q['target_calls']==1152
 assert q['policy']['actual_image_roles']==['parent','candidate'] and q['policy']['private_OFF_module_residency_proven']
 profiles.append({k:q[k]for k in fields});inputs[proof.name]=sha(proof);inputs[end.name]=sha(end)
print(json.dumps(dict(passed=True,read_only=True,GPU_used=False,new_model_requests=0,profiles=profiles,completed_case_inputs_sha256=inputs,final_strong_inventory_crosscheck_pending=True)))
'''
run = subprocess.run([
    'ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -',
], input=remote.encode(), capture_output=True, timeout=40)
with (H/'long-profile-costs-input-exit.json').open('x') as f:
    json.dump(dict(actual_exit_code=run.returncode, read_only=True,
                   GPU_used=False, new_model_requests=0,
                   reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), f, indent=2)
    f.write('\n')
with (H/'long-profile-costs-input.stderr').open('xb') as f:
    f.write(run.stderr)
if run.returncode:
    with (H/'long-profile-costs-input.failed.stdout').open('xb') as f:
        f.write(run.stdout)
    raise SystemExit(run.returncode)
data = json.loads(run.stdout)
early = json.loads((H/'profile-comparison-summary.json').read_bytes())
assert data['passed'] and data['completed_case_inputs_sha256'] == early['input_sha256']
with (H/'long-profile-costs-input.json').open('xb') as f:
    f.write(run.stdout)
print(json.dumps(dict(passed=True, profiles=len(data['profiles']),
                      exact_prior_profile_hashes=True, new_GPU_work=False)))
