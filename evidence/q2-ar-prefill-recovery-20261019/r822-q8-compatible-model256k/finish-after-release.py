# SPDX-License-Identifier: MIT
"""Observe the exact existing driver, then collect/replay; never launch a GPU job."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
p = read(H / 'window-plan.json')
identity = read(H / 'driver-tool-handle.json')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def live_driver():
    try:
        fields = Path('/proc', str(identity['local_driver_child_pid']), 'stat').read_text().rsplit(') ', 1)[1].split()
    except FileNotFoundError:
        return False
    assert int(fields[19]) == identity['start_ticks'], 'Driver PID reused; no restart authority'
    return fields[0] != 'Z'


def event(value):
    value['at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with (H / 'completion-driver-events.jsonl').open('a') as f:
        f.write(json.dumps(value) + '\n')
    print(json.dumps(value), flush=True)


started = time.monotonic()
stages = []
error = None
assert sha(H / 'window-plan.json') == (H / 'window-plan.sha256').read_text().strip()
assert live_driver(), 'Observe the existing live driver before waiting'
source_pins = {n: sha(H / n) for n in ('collect.py', 'replay.py', 'finish-after-release.py')}
(H / 'completion-driver-start.json').write_text(json.dumps(dict(pid=os.getpid(),
    driver_identity=identity, plan_sha256=sha(H / 'window-plan.json'),
    source_sha256=source_pins, new_GPU_work=False, future_grant=False), indent=2) + '\n')
next_beat = started
try:
    receipt = H / 'actual-window-driver-result.json'
    while not receipt.is_file():
        assert live_driver(), 'Existing driver is terminal without a receipt; inspect, do not restart'
        now = time.monotonic()
        if now - started > p['whole_seconds'] + 900:
            raise TimeoutError('Read-only completion observation deadline; no restart authority')
        if now >= next_beat:
            event(dict(event='existing_driver_verified_live', pid=identity['local_driver_child_pid'],
                       start_ticks=identity['start_ticks'], elapsed_s=now-started))
            next_beat = now + 30
        time.sleep(2)
    driver = read(receipt)
    assert driver['identity']['pid'] == identity['local_driver_child_pid']
    assert driver['identity']['start_ticks'] == identity['start_ticks']
    for role, script, seconds in [('collection', 'collect.py', 1200), ('saved_CPU_replay', 'replay.py', 900)]:
        if role == 'saved_CPU_replay' and (driver['actual_child_exit_code'] != 0 or not read(H / 'verification.json')['passed']):
            break
        assert sha(H / script) == source_pins[script]
        env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
        argv = [sys.executable, '-B', str(R/'tools/thermal-run.py'), '--output',
                str(H/('completion-'+role+'-thermal')), '--timeout', str(seconds), '--limit-c', '98',
                '--', sys.executable, '-B', str(H/script)]
        with (H/('completion-'+role+'-driver.log')).open('xb') as output:
            child = subprocess.Popen(argv, cwd=R, env=env, stdout=output, stderr=subprocess.STDOUT)
            while child.poll() is None:
                event(dict(event='bounded_postprocessing_live', role=role, child_pid=child.pid))
                time.sleep(20)
            code = child.wait()
        stages.append(dict(role=role, actual_exit_code=code))
        event(dict(event='postprocessing_terminal', role=role, actual_exit_code=code))
        if code != 0:
            break
except BaseException as exc:
    error = repr(exc)
result = dict(passed=error is None and len(stages)==2 and all(s['actual_exit_code']==0 for s in stages),
              stages=stages, error=error, elapsed_s=time.monotonic()-started,
              new_GPU_work=False, no_workload_restart=True, future_grant=False)
(H / 'completion-driver-result.json').write_text(json.dumps(result, indent=2) + '\n')
event(dict(event='completion_driver_terminal', **result))
raise SystemExit(0 if result['passed'] else 1)
