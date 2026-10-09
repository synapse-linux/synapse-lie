# SPDX-License-Identifier: MIT
"""CPU fixtures for the exact Mini identity and stop-on-first-failure gate."""
import hashlib
import json
from pathlib import Path
import tempfile

from trial_result import result


def main():
    task = 'break-filter-js-from-html'
    checks = 0
    with tempfile.TemporaryDirectory(prefix='lie-trial-result-') as directory:
        job = Path(directory)
        path = job / (task + '__fixture') / 'result.json'
        path.parent.mkdir()
        trial = {'task_name': task, 'started_at': '2026-10-09T15:06:10Z',
                 'finished_at': '2026-10-09T15:07:45Z', 'exception_info': None,
                 'verifier_result': {'rewards': {'reward': 1.0}}}
        def write():
            path.write_text(json.dumps(trial))
        for identity in (task, 'terminal-bench/' + task):
            trial['task_name'] = identity
            for reward, exception, expected in ((1.0, None, True), (0.0, None, False),
                                               (1.0, {'exception_type': 'Error'}, False),
                                               (None, {'exception_type': 'BadRequestError'}, False)):
                trial['verifier_result'] = None if reward is None else {'rewards': {'reward': reward}}
                trial['exception_info'] = exception
                write()
                row = result(job, task)
                assert row['passed'] is expected and row['original_task_name'] == identity
                assert row['result_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
                checks += 1
        for identity, finished in (('other-suite/' + task, 'done'), ('wrong-task', 'done'),
                                   (task, None)):
            trial.update(task_name=identity, finished_at=finished)
            write()
            try:
                result(job, task)
            except RuntimeError:
                checks += 1
            else:
                raise AssertionError('Invalid trial accepted')
        trial.update(task_name=task, finished_at='done')
        write()
        duplicate = job / (task + '__duplicate') / 'result.json'
        duplicate.parent.mkdir()
        duplicate.write_bytes(path.read_bytes())
        try:
            result(job, task)
        except RuntimeError:
            checks += 1
        else:
            raise AssertionError('Duplicate trial accepted')
    print(json.dumps({'actual_exit_code': 0, 'checks': checks, 'GPU_execution': False}))


if __name__ == '__main__':
    main()
