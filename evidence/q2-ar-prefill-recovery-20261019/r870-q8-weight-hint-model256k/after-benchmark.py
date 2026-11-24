# SPDX-License-Identifier: MIT
"""Observe the existing launcher; collect its retired result without restarting it."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def identity(pid):
    try:
        root = Path('/proc', str(pid))
        fields = (root / 'stat').read_text().rsplit(') ', 1)[1].split()
        return dict(pid=pid, start_ticks=int(fields[19]), state=fields[0],
                    argv=(root / 'cmdline').read_bytes().split(b'\0')[:-1])
    except (FileNotFoundError, ProcessLookupError):
        return None


def original_live(state):
    expected = state['original_local_launcher']
    actual = identity(expected['pid'])
    if actual is None or actual['state'] in ('Z', 'X'):
        return False
    assert actual['start_ticks'] == expected['start_ticks'], 'Original launcher PID reused'
    assert actual['argv'][1:] == [b'-B', os.fsencode(H / 'launch-window.py')], 'Original launcher command changed'
    return True


def save(name, value):
    with (H / name).open('x') as out:
        json.dump(value, out, indent=2)
        out.write('\n')


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    state = read(H / 'inflight-state.json')
    plan = read(H / 'window-plan.json')
    assert sha(H / 'window-plan.json') == state['plan_sha256']
    assert state['unified_exec_session'] == 99986
    assert not (H / 'after-benchmark-start.json').exists(), 'No duplicate completion observer'
    assert original_live(state), 'Original launcher is not confirmed live'
    pins = {name: sha(H / name) for name in
            ['after-benchmark.py', 'drive-window.py', 'collect.py', 'publish-result.py',
             'safe-extraction.py', 'external-check.py', 'window-plan.json']}
    assert pins['drive-window.py'] == plan['local_driver_sha256']
    assert pins['publish-result.py'] == state['publisher_source_sha256']
    own = identity(os.getpid())
    save('after-benchmark-start.json', dict(pid=os.getpid(), start_ticks=own['start_ticks'],
        original_launcher=state['original_local_launcher'], unified_session=99986,
        plan_sha256=state['plan_sha256'], source_sha256=pins, remote_calls_before_retirement=0,
        benchmark_restart_allowed=False, future_grant=False))
    def interrupted(number, _):
        raise RuntimeError('Completion observer received signal ' + str(number))
    for number in [signal.SIGHUP, signal.SIGTERM, signal.SIGINT]:
        signal.signal(number, interrupted)
    start, next_beat, absent_since = time.monotonic(), 0, None
    stages, error, code = [], None, 1
    try:
        while not (H / 'actual-window-driver-result.json').exists():
            assert time.monotonic() - start < plan['whole_seconds'] + 660, 'Original launcher observation deadline'
            if original_live(state):
                absent_since = None
            else:
                absent_since = absent_since or time.monotonic()
                assert time.monotonic() - absent_since < 15, 'Launcher absent without a terminal driver receipt; no restart'
            if time.monotonic() >= next_beat:
                print(json.dumps(dict(event='waiting_for_original_launcher', pid=state['original_local_launcher']['pid'],
                    start_ticks=state['original_local_launcher']['start_ticks'], remote_calls=0)), flush=True)
                next_beat = time.monotonic() + 30
            time.sleep(1)
        actual = read(H / 'actual-window-driver-result.json')
        assert actual['identity'] == state['original_local_launcher']
        assert actual['actual_child_exit_code'] == 0 and not actual['timeout'] and actual['error'] is None
        assert not original_live(state), 'Terminal receipt contradicts original launcher liveness'
        for name, pin in pins.items():
            assert sha(H / name) == pin, name
        spec = importlib.util.spec_from_file_location('qualified_completion_driver', H / 'drive-window.py')
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        thermal = [sys.executable, '-B', str(ROOT / 'tools/thermal-run.py')]
        for stem, script, timeout in [('completion-collection', 'collect.py', 1150),
                                      ('completion-publication', 'publish-result.py', 240)]:
            argv = thermal + ['--output', str(H / (stem + '-thermal')), '--timeout', str(timeout),
                '--limit-c', '98', '--', sys.executable, '-B', str(H / script)]
            result = driver.supervise(argv, stem, timeout + 50)
            stages.append(dict(stage=stem, **result))
            code = 124 if result['timeout'] else 1 if result['error'] else result['actual_child_exit_code']
            if code:
                break
    except BaseException as exc:
        error, code = repr(exc), 1
    result = dict(passed=code == 0, actual_exit_code=code, stages=stages, error=error,
        elapsed_s=time.monotonic() - start, plan_sha256=state['plan_sha256'], source_sha256=pins,
        original_benchmark_restarted=False, future_grant=False)
    save('completion-result.json', result)
    print(json.dumps(result), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
