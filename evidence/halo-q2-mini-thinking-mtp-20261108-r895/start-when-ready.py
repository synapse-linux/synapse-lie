# SPDX-License-Identifier: MIT
"""One requested thinking Mini after verified OFF retirement; no overlap or retry."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[1]
PRIOR = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r893'
STOP = False


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(name, value):
    with (H / name).open('x') as target:
        json.dump(value, target, indent=2)
        target.write('\n')


def identity(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in ('Z', 'X') else int(fields[19])


def emit(event, **values):
    row = dict(event=event, at_ns=time.time_ns(), **values, future_grant=False)
    with (H / 'automatic-events.jsonl').open('a') as target:
        target.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def interrupt(_number, _frame):
    global STOP
    STOP = True


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert not (H / 'window-plan.json').exists(), 'No retry of a frozen window'
    checks = read(H / 'host-controls.json')
    assert checks['passed'] and checks['GPU_used'] is False
    pins = dict(checks['source_sha256'])
    pins.update({n: sha(H / n) for n in ('host-controls.json', 'preparation.json',
                                       'plan-draft.json', 'normal-build-binding.json')})
    assert 'start-when-ready.py' in pins and 'freeze.py' in pins
    thermal_sha = sha(R / 'tools/thermal-run.py')
    prior_plan_sha = sha(PRIOR / 'window-plan.json')
    assert prior_plan_sha == '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
    import predecessor
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    start = time.monotonic()
    wait_deadline = start + read(PRIOR / 'window-plan.json')['whole_seconds'] + 1800
    save('local-wait-start.json', dict(pid=os.getpid(),start_ticks=identity(os.getpid()),
        prior_label=PRIOR.name,prior_plan_sha256=prior_plan_sha,
        state='WAITING_FOR_COMPLETE_OFF_COLLECTION',GPU_admitted=False,remote_stage=False,future_grant=False))
    while True:
        assert not STOP, 'Thinking comparison cancelled before admission'
        assert all(sha(H / n) == pin for n,pin in pins.items()), 'Prepared inputs changed while waiting'
        try:
            prior = predecessor.bind_collected(PRIOR)
            break
        except predecessor.NotReady:
            assert time.monotonic() < wait_deadline, 'OFF collection wait deadline; no restart'
            assert not (PRIOR / 'automatic-failure.json').exists(), 'Original OFF lifecycle failed; retain evidence and stop'
            previous = read(PRIOR / 'automatic-start.json')
            assert identity(previous['pid']) == previous['start_ticks'], 'Original OFF controller no longer live; no inferred completion'
            emit('waiting_for_original_OFF_collection',prior_label=PRIOR.name,remote_stage=False,GPU_admitted=False)
            time.sleep(30)
    watcher = dict(retired=True, original_failed_review_preserved=True,complete_original_coverage=19)
    save('automatic-start.json', dict(pid=os.getpid(), start_ticks=identity(os.getpid()),
        label=read(H / 'plan-draft.json')['label'], source_sha256=pins,
        prior_plan_sha256=prior_plan_sha, prior_collection_watcher=watcher,
        state='READY_FOR_FRESH_THINKING_COMPARISON_GATES', GPU_admitted=False, remote_stage=False,
        requested_once=True, no_automatic_retry=True, future_grant=False))

    def verify():
        assert all(sha(H / n) == pin for n, pin in pins.items()), 'Prepared Mini inputs changed'
        assert sha(R / 'tools/thermal-run.py') == thermal_sha
        assert sha(PRIOR / 'window-plan.json') == prior_plan_sha

    def command(name, script, seconds):
        verify()
        argv = [sys.executable, '-B', str(R / 'tools/thermal-run.py'), '--output',
                str(H / ('automatic-' + name + '-thermal')), '--limit-c', '98',
                '--timeout', str(seconds), '--', sys.executable, '-B', str(H / script)]
        with (H / ('automatic-' + name + '.stdout')).open('xb') as out, \
                (H / ('automatic-' + name + '.stderr')).open('xb') as err:
            child = subprocess.run(argv, cwd=R, stdout=out, stderr=err, timeout=seconds + 30)
        save('automatic-' + name + '-exit.json', dict(actual_exit_code=child.returncode))
        emit('command_finished', command=name, actual_exit_code=child.returncode)
        assert child.returncode == 0, 'One-shot command failed: ' + name

    assert not STOP, 'Cancelled before admission'
    command('freeze', 'freeze.py', 240)
    assert (H / 'window-plan.json').exists()
    plan_sha = sha(H / 'window-plan.json')
    assert plan_sha == (H / 'window-plan.sha256').read_text().strip()
    assert not STOP, 'Cancelled before stage'
    command('launch', 'launch-window.py', 240)
    deadline = time.monotonic() + read(H / 'window-plan.json')['whole_seconds'] + 1800
    admission_deadline = time.monotonic() + 120
    observation = 0
    admitted = False
    while time.monotonic() < deadline:
        assert not STOP, 'Local monitor stopped; existing keeper retains automatic bounded closure'
        verify()
        assert sha(H / 'window-plan.json') == plan_sha, 'Frozen plan changed'
        observation += 1
        with (H / ('automatic-observe-' + str(observation) + '.json')).open('xb') as out, \
                (H / ('automatic-observe-' + str(observation) + '.stderr')).open('xb') as err:
            result = subprocess.run([sys.executable, '-B', str(H / 'read-status.py')],
                                    cwd=R, stdout=out, stderr=err, timeout=55)
        if result.returncode:
            emit('read_only_observation_failed', actual_exit_code=result.returncode,
                 restart=False, workload_termination_inferred=False)
            time.sleep(30)
            continue
        current = read(H / ('automatic-observe-' + str(observation) + '.json'))
        assert current.get('plan_sha256') == plan_sha
        if current.get('admission') and not admitted:
            save('actual-admission.json', current['admission'])
            admitted = True
        tasks = current.get('tasks', [])
        emit('original_Mini_observed', state=current['state'], admitted=admitted,
             session_state=current.get('session_state'), completed=len(tasks),
             passed=sum(t['passed'] for t in tasks),
             active_commands=[c['name'] for c in current.get('active_commands', [])],
             keeper_live=current.get('keeper_live') is not None,
             server_live=current.get('server_live') is not None)
        if current.get('release') is not None and current.get('keeper_live') is None \
                and current.get('server_live') is None:
            command('collect', 'collect.py', 1800)
            command('summary', 'make-summary.py', 300)
            summary = read(H / 'task-summary.json')
            save('automatic-result.json', dict(actual_exit_code=0, plan_sha256=plan_sha,
                requested=summary['requested'], completed=summary['completed'],
                reward_one=summary['reward_one'], exceptions=summary['exceptions'],
                elapsed_seconds=time.monotonic() - start, future_grant=False))
            emit('Mini_collected', requested=summary['requested'], completed=summary['completed'],
                 passed=summary['reward_one'], exceptions=summary['exceptions'])
            return 0
        if not admitted and time.monotonic() >= admission_deadline:
            raise RuntimeError('Detached keeper has no admission receipt after 120s; no retry')
        time.sleep(30)
    raise TimeoutError('Original Mini observation deadline; no restart')


if __name__ == '__main__':
    try:
        code = main()
    except BaseException as error:
        emit('automatic_lifecycle_stopped', error_type=type(error).__name__,
             error=str(error) if isinstance(error, (AssertionError, RuntimeError, TimeoutError)) else 'Local lifecycle exception',
             restart=False)
        save('automatic-failure.json', dict(actual_exit_code=1, error_type=type(error).__name__,
                                          original_runs_preserved=True, future_grant=False))
        code = 1
    raise SystemExit(code)
