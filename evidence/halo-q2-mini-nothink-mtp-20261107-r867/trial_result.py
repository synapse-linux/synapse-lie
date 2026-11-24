# SPDX-License-Identifier: MIT
"""Read one completed Mini trial without changing its identity or verdict."""
import hashlib
import json


def result(job, task):
    paths = list(job.glob('*__*/result.json'))
    if len(paths) != 1:
        raise RuntimeError('Expected exactly one trial receipt: ' + task)
    path = paths[0]
    raw = path.read_bytes()
    trial = json.loads(raw)
    # Mini emits either its bare name or the explicit terminal-bench namespace.
    # Do not use basename/endswith: another suite's task must not be accepted.
    if trial['task_name'] not in (task, 'terminal-bench/' + task):
        raise RuntimeError('Wrong trial: ' + task)
    if not trial.get('finished_at'):
        raise RuntimeError('Unfinished trial: ' + task)
    rewards = (trial.get('verifier_result') or {}).get('rewards') or {}
    return {
        'task': task, 'original_task_name': trial['task_name'],
        'passed': rewards.get('reward') == 1 and trial.get('exception_info') is None,
        'rewards': rewards, 'exception_info': trial.get('exception_info'),
        'result_path': str(path), 'result_sha256': hashlib.sha256(raw).hexdigest(),
        'started_at': trial['started_at'], 'finished_at': trial['finished_at'],
    }
