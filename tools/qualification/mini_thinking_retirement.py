# SPDX-License-Identifier: MIT
"""Read the completed original thinking Mini as a later build predecessor.

No SSH, staging, admission, retry, publication or GPU execution. Reuses the
unchanged full native/collection verifier, including its failed-task semantics.
"""
import argparse
import csv
import hashlib
import importlib
import io
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
R = Q.parents[1]
LABEL = 'halo-q2-mini-thinking-mtp-20261108-r895'
PLAN_SHA = '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
FIRST_LABEL = 'halo-q2-mini-nothink-mtp-20261108-r891'
FIRST_PLAN_SHA = '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
SOURCES = {
    'mini_thinking_comparison.py': 'a93a746f11a5c867d3164565d7324106a3e559ad1af809d9bb034a86bac4d1d3',
    'mini_combined_report.py': '984484d3dd2bba12a5dd73dc7073097912c24ef6d201cfd71e9d035d093d8ec2',
    'mini_verifier_evidence.py': 'f10f54e5e39f9bcff74256c869e98d3f67d57b7a4e58250a9773fd99056b92ea',
    'mini_continuation_retirement.py': 'a87a1ec35d05f6a72191684adc2719c8be2856f3e28d0173a968a1df6a5a12af',
    'mini_executor_outcomes.py': '9b829ad3bfc27bf63f593b5909d4daf67c29af7e1a20f20f6413842f9a95eb2a',
}
TERMINAL = ('plan.json', 'admission.json', 'independent-review.json', 'strong-closure.json',
            'release.json', 'external-check.json', 'external-check-exit.json', 'external-check.stderr')
LOCAL = ('window-plan.json', 'window-plan.sha256', 'collection-verification.json',
         'automatic-result.json', 'task-summary.json', 'host-controls.json',
         'thinking-off-vs-on.json', 'thinking-off-vs-on.csv')


class NotReady(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check_report(report, rows, binding):
    """Reconcile the published table with independently reread ON native rows."""
    assert report['schema'] == 'lie.original-mini-thinking-comparison.v1'
    assert type(report['original_tasks']) is int and report['original_tasks'] == 19
    for field, expected in [('off_process_scopes', 2), ('on_process_scopes', 1)]:
        assert type(report[field]) is int and report[field] == expected, field
    assert report['original_first_timeout_preserved'] is True
    assert report['on_source_receipts'] == binding
    assert report['reporter_source_sha256'] == SOURCES['mini_thinking_comparison.py']
    assert report['verifier_evidence']['classifier_source_sha256'] == SOURCES['mini_verifier_evidence.py']
    for flag in ('quality_promoted', 'new_GPU_work', 'future_grant',
                 'raw_verdict_changes_are_mode_quality_gains', 'paired_repetitions_or_statistical_quality_gain'):
        assert report[flag] is False, flag
    assert len(rows) == len(report['tasks']) == len({row['task'] for row in rows}) == 19
    for actual, published in zip(rows, report['tasks'], strict=True):
        assert type(actual['passed']) is type(published['on_passed']) is bool
        assert type(actual['reasoning_tokens']) is int
        for native, table in [('task', 'task'), ('passed', 'on_passed'),
                              ('exception_type', 'on_exception_type'),
                              ('task_wall_seconds', 'on_task_seconds'),
                              ('native_receipt_sha256', 'on_receipt_sha256'),
                              ('reasoning_tokens', 'on_reasoning_tokens')]:
            assert actual[native] == published[table], table
    assert type(report['on_reward_one']) is int
    assert report['on_reward_one'] == sum(row['passed'] for row in rows)


def check_csv(report, path):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(report['tasks'][0]), lineterminator='\n')
    writer.writeheader();writer.writerows(report['tasks'])
    assert Path(path).read_bytes() == data.getvalue().encode(), 'Published CSV no longer matches JSON'


def load_verifier():
    for name, pin in SOURCES.items():
        assert sha(Q / name) == pin, name
    return importlib.import_module('mini_thinking_comparison')


def bind_collected(directory):
    directory = Path(directory)
    root = directory / LABEL
    if not all((directory / name).is_file() for name in LOCAL) or not all((root / name).is_file() for name in TERMINAL):
        raise NotReady('Original thinking Mini19 collection, final comparison and external retirement are not complete')
    assert directory.name == LABEL and sha(directory / 'window-plan.json') == PLAN_SHA
    reference = directory.parent / FIRST_LABEL / 'window-plan.json'
    assert sha(reference) == FIRST_PLAN_SHA
    verifier = load_verifier()
    try:
        rows, binding = verifier.prepared_on(directory, read(reference))
    except verifier.original.retirement.NotReady as error:
        raise NotReady(str(error)) from error
    report = read(directory / 'thinking-off-vs-on.json')
    check_report(report, rows, binding)
    check_csv(report, directory / 'thinking-off-vs-on.csv')
    plan, admission, strong, external = [read(root / name) for name in
        ('plan.json', 'admission.json', 'strong-closure.json', 'external-check.json')]
    # Full artifact/native/owned-container/retirement checks above are delegated
    # to the pinned original verifier, not replaced with this small projection.
    return dict(label=LABEL, plan_sha256=PLAN_SHA, boot_id=plan['boot_id'],
        remote_root=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / LABEL),
        registry_path=plan['registry_path'], registry_tail=external['registry_tail'],
        previous_registry_event=plan['previous_registry_event'], model_assets=plan['model_assets'],
        supervisor_pid=admission['supervisor_pid'], supervisor_start_ticks=admission['supervisor_start_ticks'],
        owned_identities=strong['owned_identities'], strong_sha256=binding['strong_sha256'],
        release_sha256=binding['release_sha256'], original_operational_passed=True,
        local_terminal_receipt_sha256={name: sha(root / name) for name in TERMINAL},
        collection_verification_sha256=sha(directory / 'collection-verification.json'),
        final_comparison_sha256=sha(directory / 'thinking-off-vs-on.json'),
        final_comparison_csv_sha256=sha(directory / 'thinking-off-vs-on.csv'),
        original_tasks=19, reward_one=sum(row['passed'] for row in rows),
        native_exceptions=sum(row['exception_type'] is not None for row in rows),
        native_failures_preserved=True, original_first_timeout_preserved=True,
        quality_promoted=False, future_grant=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    assert args.directory.resolve() == R / 'evidence' / LABEL
    try:
        result = bind_collected(args.directory)
    except NotReady as error:
        print(json.dumps(dict(state='WAITING_FOR_THINKING_MINI_RETIREMENT', reason=str(error),
            remote_action=False, admitted=False, new_GPU_work=False, future_grant=False)))
        return 75
    print(json.dumps(dict(passed=True, original_tasks=result['original_tasks'],
        reward_one=result['reward_one'], native_exceptions=result['native_exceptions'],
        read_only=True, admitted=False, new_GPU_work=False, future_grant=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
