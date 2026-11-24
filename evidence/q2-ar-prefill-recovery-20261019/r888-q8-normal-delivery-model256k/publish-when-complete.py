# SPDX-License-Identifier: MIT
"""Publish saved numeric comparison once after the original collector; no SSH."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[2]
STOP = False


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    for attempt in range(3):
        try:
            return json.loads(path.read_bytes())
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(.1)


def identity(pid):
    try:
        f = Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if f[0] in ('Z', 'X') else int(f[19])


def emit(event, **values):
    print(json.dumps(dict(event=event, at_ns=time.time_ns(), **values,
                          new_GPU_work=False, model_restarted=False, future_grant=False)), flush=True)


def stop(_number, _frame):
    global STOP
    STOP = True


def main():
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert not (H / 'complete-comparison').exists(), 'Do not replace a published comparison'
    checks = read(H / 'publication-method-checks.json')
    assert checks['passed'] is True and checks['current_R888_result'] is False
    pins = dict(checks['source_sha256'])
    pins.update({n: sha(H / n) for n in ('publication-method-checks.json', 'publish-when-complete.py', 'window-plan.json')})
    thermal_sha = sha(R / 'tools/thermal-run.py')
    assert pins['window-plan.json'] == 'a42aba427ccbe9b49298f089b327e565c321780a47f8493a61a49593c5638f4d'
    collector = read(H / 'automatic-collection-start.json')
    assert identity(collector['pid']) == collector['start_ticks'] or (H / 'automatic-collection-result.json').exists()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    start = time.monotonic()
    deadline = start + read(H / 'window-plan.json')['whole_seconds'] + 2400
    with (H / 'automatic-publication-start.json').open('x') as out:
        json.dump(dict(pid=os.getpid(), start_ticks=identity(os.getpid()), source_sha256=pins,
            original_collector_pid=collector['pid'], original_collector_start_ticks=collector['start_ticks'],
            thermal_wrapper_sha256=thermal_sha,
            actual_GPU_ownership=False, new_GPU_work=False, no_SSH=True, no_model_restart=True,
            no_automatic_retry=True, future_grant=False), out, indent=2)
        out.write('\n')
    beat = 0
    while not ((H / 'verification.json').is_file() and (H / 'automatic-collection-result.json').is_file()):
        assert not STOP, 'Local numeric publication cancelled; original tasks unaffected'
        assert time.monotonic() < deadline, 'Original collection deadline; no restart'
        assert all(sha(H / n) == v for n, v in pins.items()), 'Publication inputs changed'
        assert identity(collector['pid']) in (None, collector['start_ticks']), 'Original collector PID reused'
        if (H / 'automatic-collection-result.json').is_file():
            assert read(H / 'automatic-collection-result.json')['actual_collection_wrapper_exit_code'] == 0
        if time.monotonic() >= beat:
            emit('waiting_for_original_collector', original_collector_live=identity(collector['pid']) == collector['start_ticks'],
                 elapsed_seconds=time.monotonic() - start)
            beat = time.monotonic() + 60
        time.sleep(5)
    assert not STOP and all(sha(H / n) == v for n, v in pins.items())
    assert sha(R / 'tools/thermal-run.py') == thermal_sha
    argv = [sys.executable, '-B', str(R / 'tools/thermal-run.py'), '--output',
            str(H / 'automatic-publication-thermal'), '--limit-c', '98', '--timeout', '900',
            '--', sys.executable, '-B', str(H / 'publish-comparison.py')]
    with (H / 'automatic-publication.stdout').open('xb') as out, (H / 'automatic-publication.stderr').open('xb') as err:
        result = subprocess.run(argv, cwd=R, stdout=out, stderr=err, timeout=930)
    record = dict(actual_wrapper_exit_code=result.returncode, elapsed_seconds=time.monotonic() - start,
                  source_sha256=pins, original_comparison_restarted=False, new_GPU_work=False, future_grant=False)
    if (H / 'automatic-publication-thermal/result.json').is_file():
        actual = read(H / 'automatic-publication-thermal/result.json')
        record.update(actual_child_exit_code=actual['child_exit_code'], reason=actual['reason'],
                      thermal_result_sha256=sha(H / 'automatic-publication-thermal/result.json'))
    if result.returncode == 0:
        record.update(comparison_sha256=sha(H / 'complete-comparison/comparison.json'),
                      all128_contexts_CSV_sha256=sha(H / 'complete-comparison/all128-contexts.csv'))
    with (H / 'automatic-publication-result.json').open('x') as out:
        json.dump(record, out, indent=2)
        out.write('\n')
    emit('numeric_publication_finished', actual_exit_code=result.returncode)
    return result.returncode


if __name__ == '__main__':
    try:
        code = main()
    except BaseException as error:
        emit('numeric_publication_stopped', error_type=type(error).__name__)
        with (H / 'automatic-publication-failure.json').open('x') as out:
            json.dump(dict(actual_exit_code=1, error_type=type(error).__name__, new_GPU_work=False,
                           original_tasks_untouched=True, future_grant=False), out, indent=2)
            out.write('\n')
        code = 1
    raise SystemExit(code)
