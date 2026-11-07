# SPDX-License-Identifier: MIT
"""After complete Mini collection only, freeze/build/collect the one Q8 host link."""
import datetime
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
MINI = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r867'
MINI_SHA = '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ready(directory, wanted):
    directory = Path(directory)
    required = ['collection-verification.json', 'task-summary.json', 'task-summary.csv']
    if not all((directory / n).is_file() for n in required):
        return None
    verified, summary = (read(directory / n) for n in required[:2])
    assert verified['plan_sha256'] == summary['plan_sha256'] == wanted
    assert verified['passed'] and verified['inventory_verified'] and verified['external_passed']
    assert verified['original_operational_passed'] and verified['original_review_passed']
    assert summary['complete'] and summary['requested'] == summary['completed'] == 19
    # Task quality is reported, never turned into a gate for this host build.
    return dict(complete=True, plan_sha256=wanted,
        reward_one=summary['reward_one'], all_tasks_passed=summary['all_tasks_passed'],
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'])


def verify_inputs(record, root=R):
    assert record['schema'] == 'lie.after-mini-Q8-host-build-inputs.v1'
    assert record['required_Mini_plan_sha256'] == MINI_SHA
    assert record['model_inference_authorized_by_controller'] is False
    for name, pin in record['files'].items():
        path = Path(root) / name
        assert path.is_file() and not path.is_symlink() and sha(path) == pin, name


def emit(state, **values):
    row = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), state=state,
               **values, model_inference=False, numerical_compilation=False, future_grant=False)
    with (H / 'after-mini-controller-events.jsonl').open('a') as output:
        output.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    inputs = read(H / 'after-mini-controller-inputs.json')
    verify_inputs(inputs)
    assert sha(MINI / 'window-plan.json') == MINI_SHA
    if sys.argv[1:] == ['--check-inputs-only']:
        print(json.dumps(dict(passed=True, remote_calls=0, stage=False, check_only=True)))
        return 0
    assert not sys.argv[1:]
    assert not (H / 'masked-build-plan.json').exists(), 'An existing scope is never restarted'
    plan = read(MINI / 'window-plan.json')
    initial = read(MINI / 'initial-application-proof.json')
    assert initial['plan_sha256'] == MINI_SHA
    deadline = (datetime.datetime.fromisoformat(initial['admission']['at']) +
                datetime.timedelta(seconds=plan['whole_seconds'] + 2400)).timestamp()
    fields = Path('/proc', str(os.getpid()), 'stat').read_text().rsplit(') ', 1)[1].split()
    with (H / 'after-mini-controller-start.json').open('x') as output:
        json.dump(dict(pid=os.getpid(), start_ticks=int(fields[19]), group=int(fields[2]),
            source_sha256=sha(Path(__file__)), inputs_sha256=sha(H / 'after-mini-controller-inputs.json'),
            required_Mini_plan_sha256=MINI_SHA, absolute_wait_deadline_UTC=deadline,
            sole_followup='R868 GPU-masked host build; no numerical compile or model request',
            future_grant=False), output, indent=2)
        output.write('\n')
    while True:
        assert time.time() < deadline, 'Mini collection observation deadline'
        completed = ready(MINI, MINI_SHA)
        if completed is not None:
            break
        emit('WAITING_FOR_ORIGINAL_MINI_COLLECTION', GPU_ownership=False, remote_calls=0)
        time.sleep(30)
    verify_inputs(inputs)
    emit('MINI_COLLECTED_REVALIDATING_FOR_ONE_HOST_BUILD', Mini=completed)
    spec = importlib.util.spec_from_file_location('owned_local_driver', H / 'drive-build.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    def phase(script, stem, seconds):
        argv = [sys.executable, '-B', str(R / 'tools/thermal-run.py'),
                '--output', str(H / (stem + '-thermal')), '--timeout', str(seconds),
                '--limit-c', '98', '--', sys.executable, '-B', str(H / script)]
        return driver.supervise(argv, stem, seconds + 60)

    result = phase('freeze-build.py', 'after-mini-freeze', 180)
    if result['actual_child_exit_code'] or result['error'] or result['timeout']:
        emit('FREEZE_FAILED_NO_LAUNCH', result=result)
        return 1
    # The unchanged freezer rehashes the collected Mini and repeats live remote
    # boot/registry/keeper/KFD/model/SDK/thermal checks before creating this plan.
    frozen = read(H / 'masked-build-plan.json')
    verify_inputs(inputs)
    result = phase('drive-build.py', 'after-mini-build', frozen['whole_seconds'] + 1200)
    emit('HOST_BUILD_DRIVER_TERMINAL', result=result)
    # Preserve failed scopes too. The collector independently requires actual
    # keeper retirement, release, empty KFD and exact registry/receipt bindings.
    verify_inputs(inputs)
    collection = phase('collect-build.py', 'after-mini-collection', 1800)
    passed = (result['actual_child_exit_code'] == collection['actual_child_exit_code'] == 0
              and not result['error'] and not result['timeout']
              and not collection['error'] and not collection['timeout'])
    emit('HOST_BUILD_COLLECTED' if passed else 'HOST_BUILD_OR_COLLECTION_FAILED',
         driver_result=result, collection_result=collection)
    return 0 if passed else 1


def interrupted(number, _frame):
    raise RuntimeError('Local after-Mini controller interrupted: ' + str(number))


if __name__ == '__main__':
    for sig in [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]:
        signal.signal(sig, interrupted)
    try:
        code = main()
    except BaseException as exc:
        emit('CONTROLLER_STOPPED', error=repr(exc), no_automatic_retry=True)
        code = 1
    raise SystemExit(code)
