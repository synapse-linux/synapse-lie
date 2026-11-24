# SPDX-License-Identifier: MIT
"""Inspect the admitted keeper and its actual descendant GPU identities, read only."""
import datetime
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o',
    'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'python3 -B -'], input=(H / 'observe-progress-source.py').read_bytes(),
    capture_output=True, timeout=40)
out = dict(observed_at=stamp, actual_exit_code=result.returncode,
    stdout=result.stdout.decode(), stderr=result.stderr.decode(), read_only=True,
    workload_started_or_restarted=False)
if result.returncode == 0:
    out['observed'] = json.loads(result.stdout)
    assert out['observed']['plan_sha256'] == (H / 'window-plan.sha256').read_text().strip()
with (H / ('bounded-observation-' + stamp + '.json')).open('x') as stream:
    json.dump(out, stream, indent=2)
    stream.write('\n')
if result.returncode == 0:
    o = out['observed']
    print(json.dumps(dict(passed=True, supervisor=o['supervisor_live'],
        owned_GPU_clients=[row['identity'] for row in o['owned_KFD_clients']],
        admission=o['admission'], completed_cases=o['completed_cases'], active_walk_progress=o['active_walk_progress'], CPU_mC=o['CPU_mC'])))
else:
    print(json.dumps(out))
raise SystemExit(result.returncode)
