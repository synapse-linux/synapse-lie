# SPDX-License-Identifier: MIT
"""Read the two closed diagnostic reviews; never inspect live walk samples.

This is interim profile attribution, not the final model qualification or rate
report. It starts no GPU work and cannot change the frozen scope or reviewer.
"""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
plan_bytes = (H / 'window-plan.json').read_bytes()
plan = json.loads(plan_bytes)
proof = json.loads((H / 'actual-model-launch-proof.json').read_bytes())
want = hashlib.sha256(plan_bytes).hexdigest()
reviewer_sha = hashlib.sha256((H / 'profile-review.py').read_bytes()).hexdigest()
assert proof['passed'] and proof['plan_sha256'] == want

remote = '''import datetime,hashlib,importlib.util,json,os
from pathlib import Path
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
r=Path(ROOT);want=WANT;expected=EXPECTED
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(r/'plan.json')==want
p=json.loads((r/'plan.json').read_bytes())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(r/'profile-review.py')==REVIEWER
profiles=[];files={}
for i in (0,1):
 stem=str(i)+'-'+p['case_specs'][i]['name'];path=r/(stem+'-case-review.json')
 assert path.stat().st_size<32*1024*1024
 assert sha(path)==expected[path.name]
 q=json.loads(path.read_bytes());ex=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert ex['actual_exit_code']==ex['model_exit_code']==ex['independent_case_review_exit']==0
 assert q['candidate']is bool(i)and q['depth']==262144 and q['target_calls']==1524
 assert q['actual_prefill_chunks']==128 and q['policy']['loaded_images']['passed']
 profiles.append(q);files[path.name]=sha(path)
spec=importlib.util.spec_from_file_location('frozen_closed_profiles',r/'profile-review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ledger=m.compare_profiles(*profiles);assert ledger['closure_residual_ns']==0
assert profiles[0]['output_ids']==profiles[1]['output_ids']
arms=[]
for q in profiles:
 chunks=[{k:c[k]for k in ('frontier','start_pos','late_V','target_calls','target_ns')}for c in q['chunks']]
 assert sum(c['target_ns']for c in chunks)==q['target_ns']
 assert sum(c['target_calls']for c in chunks if not c['late_V'])==372
 assert sum(c['target_calls']for c in chunks if c['late_V'])==1152
 arms.append(dict(candidate=q['candidate'],path=q['path'],trace_sha256=q['sha256'],
  prefill=q['prefill'],decode=q['decode'],target_ns=q['target_ns'],target_calls=1524,
  prefill_durations_ns=q['prefill_durations_ns'],target_durations_ns=q['target_durations_ns'],chunks=chunks))
print(json.dumps(dict(passed=True,observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=want,closed_case_reviews_sha256=files,frozen_profile_reviewer_sha256=REVIEWER,
 profiles=arms,complete_signed_ledger=ledger,new_GPU_work=False,model_throughput_assessed=False,
 full_model_qualification_complete=False,quality_assessed=False,live_walk_samples_read=False,
 physical_memory_traffic_or_resource_cause_measured=False,frozen_workload_changed=False)))
'''.replace('ROOT', repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'])).replace('WANT', repr(want)).replace('EXPECTED', repr(proof['profile_case_reviews_sha256'])).replace('REVIEWER', repr(reviewer_sha))

command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
           '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
           'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
child = subprocess.run(command, input=remote.encode(), capture_output=True, timeout=40)
(H / 'closed-profile-costs.json').write_bytes(child.stdout)
(H / 'closed-profile-costs.stderr').write_bytes(child.stderr)
(H / 'closed-profile-costs-exit.json').write_text(json.dumps(dict(
    actual_exit_code=child.returncode, read_only=True, GPU_used=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())) + '\n')
assert child.returncode == 0, child.stderr.decode(errors='replace')
result = json.loads(child.stdout)
assert result['passed'] and result['plan_sha256'] == want
control, candidate = result['profiles']
target = candidate['target_ns'] - control['target_ns']
delta = result['complete_signed_ledger']['interval_deltas_ns']
assert sum(result['complete_signed_ledger']['kernel_delta_ns'].values()) == delta['kernel_ns']
assert delta['kernel_ns'] - delta['overlap_ns'] + delta['gap_ns'] == delta['span_ns']
print(json.dumps(dict(passed=True, diagnostic_target_delta_ns=target,
    diagnostic_other_kernel_delta_ns=delta['kernel_ns'] - target,
    diagnostic_prefill_span_delta_ns=delta['span_ns'], closure_residual_ns=0,
    model_throughput_assessed=False, live_walk_samples_read=False, new_GPU_work=False)))
