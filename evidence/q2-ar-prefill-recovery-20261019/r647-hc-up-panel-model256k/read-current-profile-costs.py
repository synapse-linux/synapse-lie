# SPDX-License-Identifier: MIT
"""Read only the two closed profile proofs of the already-running R647 scope."""
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
remote = r'''import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-up-panel-model256k-20261031-r647')
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(r/'plan.json')
assert sha(r/'plan.json')=='e380f5e6d6d193a661ee2db3b4ad4fafc8ef54094a46592a92132c65ddd927f0'
events=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
assert [x['index']for x in events if x['event']=='case_complete']in([0,1],[0,1,2]),'Read only before measured ABBA'
profiles=[];inputs={}
fields=('candidate','actual_prefill_chunks','target_calls','target_durations_ns','prefill_durations_ns','prefill_counts','prefill')
for i in [0,1]:
 stem=str(i)+'-'+plan['case_specs'][i]['name']
 proof=r/(stem+'-case-review.json');end=r/(stem+'-exit.json')
 e=read(end);assert e['actual_exit_code']==e['model_exit_code']==e['independent_case_review_exit']==0
 q=read(proof);assert q['candidate']is bool(i) and q['actual_prefill_chunks']==128 and q['target_calls']==12032
 assert q['policy']['actual_image_roles']==['parent','candidate','carry'] and q['policy']['private_OFF_module_residency_proven']
 profiles.append({k:q[k]for k in fields});inputs[proof.name]=sha(proof)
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
