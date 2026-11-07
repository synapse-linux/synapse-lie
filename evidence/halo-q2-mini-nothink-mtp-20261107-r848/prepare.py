# SPDX-License-Identifier: MIT
"""Prepare a new owner-requested original Mini; preserve the completed R792."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
OLD = H.parent / 'halo-q2-mini-nothink-mtp-20261106-r792'
LABEL = 'halo-q2-mini-nothink-mtp-20261107-r848'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    assert not (H / 'plan-draft.json').exists(), 'Do not overwrite an existing preparation'
    names = ('common.py', 'external-check.py', 'q2_process.py', 'review.py',
             'session.py', 'trial_result.py', 'launch-window.py', 'read-status.py',
             'collect.py', 'make-summary.py', 'test-preparation.py')
    for name in names:
        with (H / name).open('xb') as output:
            output.write((OLD / name).read_bytes())
    source = (OLD / 'window-runner.py').read_text()
    assert source.count('lie-q2-mini-mtp-r792-') == 1
    source = source.replace('lie-q2-mini-mtp-r792-', 'lie-q2-mini-mtp-r848-')
    (H / 'window-runner.py').write_text(source)
    before = ast.parse((OLD / 'window-runner.py').read_text())
    after = ast.parse(source)
    old_functions = {n.name: ast.dump(n, include_attributes=False)
                     for n in before.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: ast.dump(n, include_attributes=False)
                     for n in after.body if isinstance(n, ast.FunctionDef)}
    unchanged = [name for name in old_functions
                 if old_functions[name] == new_functions[name]]
    assert set(old_functions) - set(unchanged) == {'validate'}
    plan = json.loads((OLD / 'window-plan.json').read_bytes())
    plan['label'] = LABEL
    for job in plan['evaluation']['jobs']:
        job['job_name'] = job['job_name'].replace('r792-', 'r848-')
    for name in plan['local_inputs']:
        if name != 'synapse-lie-server':
            plan['local_inputs'][name] = str((H / name).relative_to(ROOT))
        assert sha(ROOT / plan['local_inputs'][name]) == (
            sha(H / name) if name != 'synapse-lie-server' else plan['server_sha256'])
        plan['staged_sha256'][name] = sha(ROOT / plan['local_inputs'][name])
    plan['runner_source_sha256'] = sha(H / 'window-runner.py')
    plan.pop('local_validation', None)
    plan['owner_direction'] = (
        'Fresh direct owner request: launch Terminal Bench Mini with no-thinking and embedded MTP. '
        'One new original Core-19 suite, one attempt/task, C1; same qualified R790 server with '
        'all39 R757 GPU images unchanged. Original Mini, Harbor, prompts, verifiers, sampling '
        'and timeout settings stay unchanged. Automatic RAM KV and live cache enabled. '
        'Previous R792 results are preserved, not overwritten or reclassified. '
        'Standing .157 authorization, GLM off, owner-waived leases/ports; all live guards '
        'and CPU100C remain. No optimization admission or future grant.')
    plan['predecessor_state'] = (
        'R843 canonical full256K original-model comparison is completed, collected, replayed '
        'and independently retired; exact strong/release receipts must match live registry. '
        'R847 private masked-build plan was frozen but never staged or admitted and is deferred '
        'for this requested Mini. Its old predecessor-bound plan cannot be reused after Mini.')
    (H / 'plan-draft.json').write_text(json.dumps(plan, sort_keys=True, indent=2) + '\n')
    record = dict(passed=True, new_GPU_work=False, original_harness_changed=False,
                  original_session_identical=sha(H/'session.py') == sha(OLD/'session.py'),
                  unchanged_runner_functions=unchanged,
                  sole_runner_change='Owned job-name prefix r792 to r848',
                  preserved_sources={n: sha(H/n) for n in names},
                  previous_completed_suite=str(OLD.relative_to(ROOT)),
                  selected_server_sha256=plan['server_sha256'])
    (H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k:v for k,v in record.items() if k != 'preserved_sources'}))


if __name__ == '__main__':
    main()
