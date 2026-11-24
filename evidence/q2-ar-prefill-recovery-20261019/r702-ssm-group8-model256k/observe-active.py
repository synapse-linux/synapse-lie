# SPDX-License-Identifier: MIT
"""Observe the existing owned launcher in its host PID namespace; never start it."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
PID = 2821121
START = 51267998
SESSION = 36268
p = json.loads((H / 'window-plan.json').read_text())
driver = H / 'actual-window-driver-result.json'
if driver.exists():
    result = json.loads(driver.read_text())
    print(json.dumps(dict(terminal=True, actual_driver_result=result,
                         observer_uses_GPU=False, restart_requested=False)))
    raise SystemExit(0)
stat = Path('/proc') / str(PID) / 'stat'
assert int(stat.read_text().rsplit(') ', 1)[1].split()[19]) == START
assert stat.stat().st_uid == os.getuid()
command = (stat.parent / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
assert str(H / 'launch-window.py') in command
rows = [json.loads(line) for line in (H / (p['label'] + '-stdout.jsonl')).read_text().splitlines()]
assert any(x['event'] == 'admitted' for x in rows)
assert not any(x['event'] == 'window_complete' for x in rows)
completed = [x for x in rows if x['event'] == 'case_complete']
assert all(x['actual_exit_code'] == 0 for x in completed)
assert not driver.exists(), 'Launcher terminated during observation; inspect its actual result'
out = dict(schema='lie.active-window-observation.v1',
    observed_at=datetime.now(timezone.utc).isoformat(), label=p['label'],
    plan_sha256=(H / 'window-plan.sha256').read_text().strip(),
    verified_local_launcher_PID=PID, verified_local_launcher_start_ticks=START,
    live_process_verified=True, local_tool_session_id=SESSION,
    observation_scope='Host PID namespace matching the escalated owned launcher; sandbox PID view is not authoritative',
    completed_cases=completed, terminal=False, performance_result_available=False,
    expected_whole_bound_s=p['whole_seconds'], observer_uses_GPU=False,
    restart_requested=False, future_grant=False)
(H / 'active-observation.json').write_text(json.dumps(out, indent=2) + '\n')
current = R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
state = json.loads(current.read_text())
state['active_window'] = out
state['owned_gpu_work_remaining'] = state['owned_GPU_work_remaining'] = True
state['latest_local_preparation'] = dict(label='R702', passed=True,
    new_binary_or_kernel=False, method_refusals=212, fresh_state_refusals=22,
    owned_helpers_unchanged=24, actual_GPU_qualification='in_progress')
state['next'] = ('Continue admitted R702 full256K on the same live session36268; '
    'never restart from an observation timeout or sandbox PID absence. '
    'After terminal collect/hash/review/replay and verify retirement/release. '
    'No full256K PP/TG yet; normalR654 retained and MTP optimization paused.')
current.write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(out, indent=2))
