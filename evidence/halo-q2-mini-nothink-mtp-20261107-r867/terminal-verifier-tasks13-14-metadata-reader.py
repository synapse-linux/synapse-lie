# SPDX-License-Identifier: MIT
"""Read finished native verifier files; export fixed categories and node names only."""
import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r867')
PLAN_SHA = '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
NODE = re.compile(r'(?:FAILED|ERROR)\s+(?:\S*/)?(test_[A-Za-z0-9_]+\.py)::(test_[A-Za-z0-9_]+)')
CONTROLS = [
    ('FAILED test_outputs.py::test_one', [('test_outputs.py', 'test_one')]),
    ('FAILED tests/test_outputs.py::test_two', [('test_outputs.py', 'test_two')]),
    ('ERROR /tests/test_outputs.py::test_three', [('test_outputs.py', 'test_three')]),
    ('FAILED /tests/test_outputs.py::test_four[param]', [('test_outputs.py', 'test_four')]),
    ('no tests ran', []),
    ('response text test_outputs.py::test_not_a_verdict', []),
]
for text, expected in CONTROLS:
    assert NODE.findall(text) == expected


def bounded(path, parent, limit):
    assert path.is_file() and not path.is_symlink()
    assert path.resolve().is_relative_to(parent.resolve())
    bits = path.read_bytes()
    assert len(bits) <= limit
    return bits


raw = bounded(ROOT / 'plan.json', ROOT, 1024 * 1024)
assert hashlib.sha256(raw).hexdigest() == PLAN_SHA
plan = json.loads(raw)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == plan['boot_id']
session = json.loads(bounded(ROOT / 'q2/session.json', ROOT, 32 * 1024**2))
rows = []
for index, task in [(12, 'llm-inference-batching-scheduler'), (13, 'configure-git-webserver')]:
    job = plan['evaluation']['jobs'][index]
    assert job['task'] == task
    runner = next(x for x in session['commands'] if x['name'] == f'runner-{index + 1:02d}')
    assert runner['actual_exit_code'] == 0
    trials = [p for p in (ROOT / 'q2/benchmark/jobs' / job['job_name']).glob('*__*') if p.is_dir()]
    assert len(trials) == 1 and not trials[0].is_symlink()
    trial = trials[0]
    receipt = bounded(trial / 'result.json', trial, 2 * 1024**2)
    result = json.loads(receipt)
    assert result.get('finished_at') and result['task_name'] in (task, 'terminal-bench/' + task)
    assert result.get('exception_info') is None
    assert ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward') == 0
    files = {}
    for name in ['test-stdout.txt', 'test-stderr.txt', 'reward.txt', 'reward.json']:
        path = trial / 'verifier' / name
        if not path.exists():
            continue
        bits = bounded(path, trial, 2 * 1024**2)
        text = bits.decode(errors='replace')
        lower = text.casefold()
        markers = ['assertionerror', 'filenotfounderror', 'syntaxerror', 'permissionerror',
                   'no tests ran', 'collection error', 'jsondecodeerror', 'command not found']
        summaries = {}
        for count, kind in re.findall(r'([0-9]+)\s+(failed|passed|skipped|errors?|warnings?|xfailed|xpassed)\b', lower):
            summaries[kind] = int(count)
        files[name] = dict(bytes=len(bits), sha256=hashlib.sha256(bits).hexdigest(),
                           marker_mentions={m: lower.count(m) for m in markers},
                           public_pytest_node_names=sorted(set('::'.join(n) for n in NODE.findall(text))),
                           last_summary_count_mentions=summaries)
    assert files
    rows.append(dict(task=task, reward=0, exception_type=None,
                     actual_runner_exit_code=runner['actual_exit_code'],
                     original_receipt_sha256=hashlib.sha256(receipt).hexdigest(), verifier_files=files))
print(json.dumps(dict(schema='lie.terminal-native-verifier-metadata-only.v1',
                      observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      plan_sha256=PLAN_SHA, format_controls_passed=len(CONTROLS), tasks=rows,
                      read_only=True, new_model_request=False, raw_log_transferred=False,
                      raw_prompt_transferred=False, raw_response_transferred=False,
                      raw_command_transferred=False, harness_modified=False)))
