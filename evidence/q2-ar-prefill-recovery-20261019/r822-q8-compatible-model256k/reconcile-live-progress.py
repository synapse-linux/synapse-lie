# SPDX-License-Identifier: MIT
"""Project one fresh exact live observation; never infer admission or restart."""
import datetime
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_bytes())
status = sorted(H.glob('status-*.json'))[-1]
transport = read(status)
assert transport['actual_exit_code'] == 0
s = json.loads(transport['stdout'])
age = (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(s['observed_at'])).total_seconds()
assert 0 <= age <= 180
p = read(H/'window-plan.json')
assert s['supervisor_exact_identity_live'] and 'release.json' not in s
assert s['admission.json']['plan_sha256'] == (H/'window-plan.sha256').read_text().strip()
assert s['KFD_live_identities'] and all(q is not None for q in s['KFD_live_identities'])
assert all(q['actual_exit_code'] == q['independent_case_review_exit'] == 0 for q in s['terminal_cases'].values())
path = H.parent/'CURRENT.json'
before = hashlib.sha256(path.read_bytes()).hexdigest()
j = read(path)
fields = ['latest_remote_window','latest_window','active_runtime','active_gpu_window','runtime','active_window']
for key in fields:
    v = j[key]
    assert v['label'] == p['label']
    assert v['keeper'] == dict(pid=s['admission.json']['supervisor_pid'],start_ticks=s['admission.json']['supervisor_start_ticks'])
    v.update(state='ADMITTED_FULL_BENCHMARK_RUNNING', live_observation=s['observed_at'],
             terminal_cases=list(s['terminal_cases']), observed_case_progress=s['case_progress'],
             performance_assessed=False, normal_artifact_promoted=False,
             owned_GPU_work_remaining=True, future_grant=False)
if '2-control-warmup-exit.json' in s['terminal_cases'] and '3-candidate-warmup-exit.json' in s['terminal_cases']:
    j['pending_normal_Q8_model']['state'] = 'ACTUAL_ROUTES_AND_BOTH_FULL_WARMUPS_PASSED_ABBA_RUNNING'
path.write_text(json.dumps(j,indent=2)+'\n')
out=dict(passed=True,source_status=str(status.relative_to(H.parents[2])),status_sha256=hashlib.sha256(status.read_bytes()).hexdigest(),
         previous_CURRENT_sha256=before,updated_CURRENT_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
         existing_scope_only=True,no_workload_restart=True,new_GPU_work=False,future_grant=False)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('progress-reconciliation-'+stamp+'.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
