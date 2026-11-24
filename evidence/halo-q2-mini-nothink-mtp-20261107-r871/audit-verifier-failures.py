# SPDX-License-Identifier: MIT
"""Audit saved native verifier failures; export only counts, categories and hashes."""
import collections
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def number(value):
    assert type(value) is int and value >= 0
    return value


plan = read(H / 'window-plan.json')
assert plan['label'] == 'halo-q2-mini-nothink-mtp-20261107-r871'
verified = read(H / 'collection-verification.json')
root = H / plan['label']
assert verified['passed'] is verified['inventory_verified'] is verified['external_passed'] is True
assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == verified['plan_sha256']
assert sha(root / 'strong-closure.json') == verified['strong_sha256']
assert sha(root / 'release.json') == verified['release_sha256']
strong = read(root / 'strong-closure.json')
inputs = {}


def bound(path):
    assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
    name = str(path.relative_to(root))
    assert path.stat().st_size <= 32 * 1024**2
    digest = sha(path)
    assert digest == strong['artifact_hashes'][name], name
    inputs[name] = digest
    return read(path)


summary = read(H / 'task-summary.json')
assert summary['plan_sha256'] == verified['plan_sha256'] and summary['completed'] == 19
review = bound(root / 'independent-review.json')
assert review['passed'] is True and review['reward_one'] == summary['reward_one'] == 13
failed = [t for t in summary['tasks'] if not t['passed'] and t['exception'] is None]
assert {t['task'] for t in failed} == {'break-filter-js-from-html', 'sparql-university',
    'configure-git-webserver', 'extract-elf', 'overfull-hbox'}
patterns = {k: re.compile(v, re.I | re.M) for k, v in {
    'assertion': r'AssertionError|^E\s+assert\b',
    'file_missing': r'FileNotFoundError|No such file or directory',
    'connection_error': r'ConnectionError|ConnectionRefusedError|connection refused|Failed to establish a new connection',
    'timeout': r'TimeoutError|timed out', 'JSON_decode_error': r'JSONDecodeError',
    'runtime_error': r'RuntimeError', 'tmux_absent': r'no server running on /tmp/tmux'}.items()}
rows = []
for task in failed:
    name = task['task']
    job = next(j for j in plan['evaluation']['jobs'] if j['task'] == name)
    receipts = list((root / 'q2/benchmark/jobs' / job['job_name']).glob('*__*/result.json'))
    assert len(receipts) == 1
    native = bound(receipts[0])
    assert sha(receipts[0]) == task['original_receipt_sha256']
    assert native['exception_info'] is None and native['verifier_result']['rewards']['reward'] == 0
    ctrf = bound(receipts[0].parent / 'verifier/ctrf.json')['results']
    counts = collections.Counter(v['status'] for v in ctrf['tests'])
    assert set(counts) <= {'passed', 'failed', 'skipped', 'pending', 'other'}
    assert number(ctrf['summary']['tests']) == len(ctrf['tests'])
    for status in ('passed', 'failed', 'skipped', 'pending', 'other'):
        assert number(ctrf['summary'][status]) == counts[status]
    assert counts['failed'] == 1
    failures = []
    for item in ctrf['tests']:
        if item['status'] != 'failed':
            continue
        assert isinstance(item['message'], str) and isinstance(item['trace'], str)
        text = item['message'] + '\n' + item['trace']
        failures.append(dict(name_sha256=hashlib.sha256(item['name'].encode()).hexdigest(),
            message_sha256=hashlib.sha256(item['message'].encode()).hexdigest(),
            trace_sha256=hashlib.sha256(item['trace'].encode()).hexdigest(),
            closed_tag_occurrences_in_saved_trace={k: len(rx.findall(text)) for k, rx in patterns.items()}))
    before = bound(root / 'q2' / (name + '-before.json'))
    after = bound(root / 'q2' / (name + '-after.json'))
    audit = bound(root / 'q2/task-metrics' / (name + '-audit.json'))
    assert audit['task_receipt_sha256'] == task['original_receipt_sha256']
    scheduler = {k: number(after['scheduler'][k]) - number(before['scheduler'][k])
                 for k in ('completed', 'cancelled', 'failed', 'output_validation_errors')}
    assert scheduler == task['scheduler_counter_deltas'] and all(v >= 0 for v in scheduler.values())
    phase_failures = {k: number(after['throughput'][k]['failed_calls']) - number(before['throughput'][k]['failed_calls'])
                      for k in ('prefill', 'decode')}
    assert all(v == audit['canonical_phase_deltas'][k]['failed_calls'] == 0 for k, v in phase_failures.items())
    loops = {k: number(after['token_loops'][k]) - number(before['token_loops'][k])
             for k in ('episodes', 'answer_episodes', 'reasoning_episodes', 'detected_jobs', 'stopped_jobs')}
    assert all(v >= 0 for v in loops.values())
    assert audit['reasoning_tokens'] == task['reasoning_tokens'] == 0
    assert number(audit['mtp']['mtp_drafted_tokens']) > 0
    assert task['actual_runner_exit_code'] == 0
    rows.append(dict(task=name, original_reward=0, original_harness_exception=None,
        original_CLI_exit=0, native_verifier_summary=ctrf['summary'], failed_native_tests=failures,
        scheduler_deltas=scheduler, completed_phase_failed_calls=phase_failures,
        loop_detector_deltas=loops, MTP=audit['mtp'], reasoning_tokens=0))
totals = {key: sum(r['native_verifier_summary'][key] for r in rows)
          for key in ('tests', 'passed', 'failed', 'skipped', 'pending', 'other')}
assert totals['tests'] == 11 and totals['passed'] == 6 and totals['failed'] == 5
record = dict(schema='lie.saved-mini-verifier-audit.v1', passed=True,
    original_run=plan['label'], original_plan_sha256=verified['plan_sha256'],
    original_strong_sha256=verified['strong_sha256'], original_release_sha256=verified['release_sha256'],
    audit_source_sha256=sha(Path(__file__)), task_summary_sha256=sha(H / 'task-summary.json'),
    verified_input_sha256=inputs, tasks=rows, native_verifier_totals=totals,
    all_five_have_native_assertion_marker=all(r['failed_native_tests'][0]['closed_tag_occurrences_in_saved_trace']['assertion'] > 0 for r in rows),
    all_five_have_zero_failed_scheduler_requests=all(r['scheduler_deltas']['failed'] == 0 for r in rows),
    all_five_have_zero_recorded_repetition_episodes=all(r['loop_detector_deltas']['episodes'] == 0 for r in rows),
    all_five_have_zero_completed_phase_failures=True, engine_root_cause_proven=False,
    GPU_numerical_equivalence_proven=False, new_task_started=False, new_model_request=False,
    new_GPU_work=False, current_R890_result=False, quality_verdicts_changed=False, future_grant=False,
    interpretation='Native task outcomes and recorded counters only. Trace-tag occurrences are text markers, not distinct exceptions. No marker is not proof of absence. Failed assertions do not identify a kernel/model/server cause.')
with (H / 'verifier-failure-audit.json').open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
print(json.dumps({k: record[k] for k in ('passed', 'original_run', 'native_verifier_totals',
    'all_five_have_native_assertion_marker', 'all_five_have_zero_failed_scheduler_requests',
    'all_five_have_zero_recorded_repetition_episodes', 'engine_root_cause_proven', 'new_GPU_work')}))
