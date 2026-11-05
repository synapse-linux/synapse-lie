# SPDX-License-Identifier: MIT
"""Read two completed cases; no model, GPU launch or workload restart."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
p = json.loads((H / 'window-plan.json').read_bytes())
source = '''from pathlib import Path
import hashlib,importlib.util,json
r=Path(BASE);p=json.loads((r/'plan.json').read_bytes())
reader=r/'profile-review.py'
assert hashlib.sha256(reader.read_bytes()).hexdigest()==p['staged_sha256']['profile-review.py']
profiles=[];source_hashes={}
for i in (0,1):
 stem=str(i)+'-'+p['cases'][i]
 e=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert e['actual_exit_code']==e['model_exit_code']==e['independent_case_review_exit']==0
 path=r/(stem+'-case-review.json');q=json.loads(path.read_bytes())
 profiles.append(q);source_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('frozen_phase_reader',reader)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ledger=m.compare_profiles(*profiles)
q=profiles[0]
assert sum(q['prefill_durations_ns'].values())==q['prefill']['kernel_ns']
rows=[dict(kernel=n,calls=q['prefill_counts'][n],total_ns=t,mean_ms_per2048_chunk=t/128e6,share_percent=t/q['prefill']['kernel_ns']*100)for n,t in sorted(q['prefill_durations_ns'].items(),key=lambda x:x[1],reverse=True)]
assert sum(v['total_ns']for v in rows)==q['prefill']['kernel_ns']
print(json.dumps(dict(passed=True,schema='lie.normal-q8-cu.live-profile-pair.v1',
 plan_sha256=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),reader_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),source_case_sha256=source_hashes,
 actual_CU_calls=[x['actual_CU_mode_calls']for x in profiles],target_calls=[x['target_calls']for x in profiles],
 all128_prefill_chunks_and_other_decode_geometry_match=True,diagnostic_profile=True,
 performance_rate_assessed=False,provisional_until_final_review=True,profile_ledger=ledger,
 control_prefill=dict(total_kernel_ns=q['prefill']['kernel_ns'],top20=rows[:20],remaining_kernel_ns=sum(v['total_ns']for v in rows[20:]),complete_kernel_calls=sum(q['prefill_counts'].values())),
 workload_started_or_restarted=False)))
'''.replace('BASE', repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label']))
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=source, text=True, capture_output=True, timeout=45)
(H / 'profile-pair-live.stderr').write_text(result.stderr)
assert result.returncode == 0, result.stderr
value = json.loads(result.stdout)
assert value['passed'] and value['actual_CU_calls'] == [0, 48] and value['target_calls'] == [48, 48]
with (H / 'profile-pair-live.json').open('x') as out:
    json.dump(value, out, indent=2)
    out.write('\n')
print(json.dumps(dict(passed=True, actual_CU_calls=[0, 48], all_other_geometry_matches=True,
    profile_closure_residuals={k: v['closure_residual_ns'] for k, v in value['profile_ledger']['phase_ledgers'].items()},
    new_GPU_work=False, performance_rate_assessed=False)))
