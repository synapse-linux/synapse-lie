# SPDX-License-Identifier: MIT
"""Observe the original Mini and collect after verified retirement; never launch it."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
PINS = {
    'read-status.py': '78dc6b3388cb6a7480a5919a360ee14f6a88b1b556a291d215833a1a22445934',
    'collect.py': '37808aa1e600eb40705281d5e9694f96315850f91a48fdac10a557b805cd36b6',
    'make-summary.py': '045ab0790d6ccb17d54d7fd4ac18fb4a48f6080d52cd86c378793d9c6a90de0b',
}
PLAN_SHA = '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
THERMAL_SHA = '17c0582bc6c6a15ba53fee2824b407cc62f46f5c3d2c6723e52317bf6f88f670'
stop_requested = False


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pins():
    assert sha(H / 'window-plan.json') == PLAN_SHA
    assert sha(ROOT / 'tools/thermal-run.py') == THERMAL_SHA
    assert all(sha(H / name) == value for name, value in PINS.items())


def emit(event, **values):
    row = dict(event=event, wall_time_ns=time.time_ns(), **values,
               new_GPU_work=False, new_model_request=False, original_Mini_restarted=False)
    with (H / 'completion-driver-events.jsonl').open('a') as output:
        output.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def command(name, script, seconds):
    pins()
    argv = [sys.executable, '-B', str(ROOT / 'tools/thermal-run.py'), '--output',
            str(H / ('completion-' + name + '-thermal')), '--timeout', str(seconds),
            '--limit-c', '98', '--', sys.executable, '-B', str(H / script)]
    emit('collection_command_start', name=name, argv=argv)
    with (H / ('completion-' + name + '-driver.log')).open('x') as log:
        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + seconds + 60
            while child.poll() is None:
                if stop_requested or time.monotonic() >= deadline:
                    raise RuntimeError('Local completion monitor interrupted or command deadline')
                emit('collection_command_live', name=name, owned_child_pid=child.pid)
                time.sleep(20)
        finally:
            if child.poll() is None:
                # Signal only this directly owned local wrapper. The existing
                # thermal wrapper owns its CPU collector child and its deadline.
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL); child.wait()
        emit('collection_command_complete', name=name, actual_exit_code=child.returncode)
        if child.returncode != 0:
            raise RuntimeError('Original collection/summary command failed: ' + name)


def interrupted(_signum, _frame):
    global stop_requested
    stop_requested = True


def main():
    assert all(os.environ.get(key) == '-1' for key in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    pins()
    assert not (H / 'collection-verification.json').exists(), 'Already collected; do not repeat'
    stat = Path('/proc', str(os.getpid()), 'stat').read_text().rsplit(') ', 1)[1].split()
    with (H / 'completion-driver-resume-1.json').open('x') as output:
        json.dump(dict(pid=os.getpid(), start_ticks=int(stat[19]), group=int(stat[2]),
            plan_sha256=PLAN_SHA, source_sha256=sha(Path(__file__)), inputs_sha256=PINS,
            original_keeper_pid=1102428, original_keeper_start_ticks=145214081,
            observation_deadline_seconds=219300, GPU_work_authorized_by_this_monitor=False,
            new_task=False, future_grant=False), output, indent=2); output.write('\n')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    deadline = time.monotonic() + 219300
    while not stop_requested and time.monotonic() < deadline:
        pins()
        try:
            child = subprocess.run([sys.executable, '-B', str(H / 'read-status.py')],
                                   capture_output=True, timeout=55)
        except subprocess.TimeoutExpired:
            emit('observation_timeout', workload_termination_inferred=False)
            time.sleep(30); continue
        if child.returncode != 0:
            emit('observation_failed', actual_exit_code=child.returncode,
                 stderr=child.stderr.decode(errors='replace')[-500:], workload_termination_inferred=False)
            time.sleep(30); continue
        observed = json.loads(child.stdout)
        assert observed['plan_sha256'] == PLAN_SHA
        keeper = observed.get('keeper_live')
        if keeper:
            assert keeper['pid'] == 1102428 and keeper['start_ticks'] == 145214081
        rows = observed.get('tasks', [])
        emit('original_scope_observed', observed_at=observed['observed_at'],
             state=observed['state'], session_state=observed.get('session_state'),
             original_keeper=keeper, server=observed.get('server_live'),
             active_commands=observed.get('active_commands'), completed=len(rows),
             passed=sum(row['passed'] for row in rows), release_present=observed.get('release') is not None)
        if (observed.get('release') is not None and keeper is None
                and observed.get('server_live') is None):
            # The existing collector independently requires strong/release
            # hashes, external-check exit0/pass, keeper absence, empty KFD and
            # matching release registry before it transfers any archive.
            command('collect', 'collect.py', 1800)
            command('summary', 'make-summary.py', 300)
            emit('terminal_evidence_collected', final_task_verdicts_unchanged=True,
                 summary_path=str(H / 'task-summary.json'), future_grant=False)
            return 0
        time.sleep(30)
    emit('local_observation_ended', interrupted=stop_requested,
         workload_termination_inferred=False, scope_restarted=False)
    return 130 if stop_requested else 2


if __name__ == '__main__':
    try:
        code = main()
    except Exception as error:
        emit('local_completion_failure', error=repr(error), scope_restarted=False)
        code = 1
    raise SystemExit(code)
