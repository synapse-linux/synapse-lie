# SPDX-License-Identifier: MIT
"""Finish collection for one existing driver; never launch/restart GPU work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def proc_identity(pid):
    try:
        parts = Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
    except FileNotFoundError:
        return None
    return dict(pid=pid, start_ticks=int(parts[19]), state=parts[0])


def driver_state(expected, receipt, current):
    """A missing observation is never success; only the exact terminal receipt is."""
    assert set(expected) == {'pid', 'start_ticks'}
    assert all(type(expected[k]) is int and expected[k] > 0 for k in expected)
    if receipt is not None:
        ident = receipt['identity']
        assert set(ident) == set(expected)
        assert all(type(ident[k]) is int and ident[k] == expected[k] for k in expected)
        assert type(receipt['actual_child_exit_code']) is int
        assert type(receipt['timeout']) is bool and (receipt['error'] is None or type(receipt['error']) is str)
        return 'terminal_success' if receipt['actual_child_exit_code'] == 0 and not receipt['timeout'] and receipt['error'] is None else 'terminal_failure'
    if current is None:
        return 'await_receipt'
    assert all(type(current[k]) is int and current[k] == expected[k] for k in expected), 'Existing launcher identity changed'
    return 'await_receipt' if current['state'] in ('Z', 'X') else 'active'


def main():
    assert sys.argv[1:] == ['--run']
    scope = read(H / 'post-exit-plan.json')
    assert scope['label'] == 'lie-hc-up-panel-model256k-20261031-r647'
    assert scope['GPU_work'] is False and scope['new_admission'] is False and scope['future_grant'] is False
    assert sha(H / 'window-plan.json') == scope['plan_sha256']
    plan = read(H / 'window-plan.json')
    for name, digest in scope['source_sha256'].items(): assert sha(R / name) == digest, name
    for name, digest in plan['analysis_source_sha256'].items(): assert sha(R / name) == digest, name
    assert not (H / 'collected.tar.zst').exists(), 'Do not duplicate an existing collection'
    spec = importlib.util.spec_from_file_location('owned_step_driver', H / 'drive-window.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert sha(H / 'drive-window.py') == plan['local_driver_sha256']
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT): signal.signal(sig, driver.interrupted)
    os.environ.update(ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1')
    start = dict(pid=os.getpid(), start_ticks=proc_identity(os.getpid())['start_ticks'],
                 scope_sha256=sha(H / 'post-exit-plan.json'), future_grant=False, GPU_work=False)
    with (H / 'post-exit-start.json').open('x') as stream: stream.write(json.dumps(start, indent=2) + '\n')
    result = dict(passed=False, GPU_work=False, existing_GPU_driver_restarted=False,
                  normal_default_changed=False, goal_complete=False, future_grant=False, steps=[])
    absent_since = None
    next_heartbeat = 0
    try:
        while True:
            file = H / 'actual-window-driver-result.json'
            receipt = read(file) if file.exists() else None
            current = proc_identity(scope['local_identity']['pid'])
            state = driver_state(scope['local_identity'], receipt, current)
            if state.startswith('terminal_'):
                result['existing_driver_result'] = receipt
                break
            if state == 'await_receipt':
                absent_since = absent_since or time.monotonic()
                if time.monotonic() - absent_since > 60: raise RuntimeError('Launcher retired but terminal receipt is missing')
            else:
                absent_since = None
            if float(Path('/proc/uptime').read_text().split()[0]) >= scope['wait_deadline_uptime_s']:
                raise TimeoutError('Existing-driver observation deadline; no restart')
            if time.monotonic() >= next_heartbeat:
                print(json.dumps(dict(event='existing_driver_observed', state=state,
                    identity=scope['local_identity'], GPU_work=False)), flush=True)
                next_heartbeat = time.monotonic() + 30
            time.sleep(1)
        # Collect failed scopes too. Stop after the collector's true failure exit;
        # never manufacture a replay/performance PASS for a failed workload.
        for index, step in enumerate(scope['steps']):
            for name, digest in scope['source_sha256'].items(): assert sha(R / name) == digest, name
            assert sha(H / 'window-plan.json') == scope['plan_sha256']
            record = driver.supervise(step['argv'], step['stem'], step['seconds'] + 60)
            result['steps'].append(dict(name=step['name'], **record))
            if record['actual_child_exit_code'] != 0 or record['timeout'] or record['error'] is not None:
                raise RuntimeError('Post-exit step failed: ' + step['name'])
            if index == 0 and state != 'terminal_success':
                raise RuntimeError('Failed GPU driver preserved and collected; no passing performance replay claimed')
        result['passed'] = True
    except BaseException as exc:
        result['error'] = repr(exc)
    result['scope_sha256'] = start['scope_sha256']
    (H / 'post-exit-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
