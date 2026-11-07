# SPDX-License-Identifier: MIT
"""Publish metadata-only final Mini results after actual retirement verification."""
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r868-q8-weight-hint-symmetric-build'
PLAN_SHA = '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
build_plan = read(BUILD / 'masked-build-plan.json')
verifier_path = BUILD / 'freeze-build.py'
assert sha(verifier_path) == build_plan['freeze_inputs_sha256']['freeze-build.py']
spec = importlib.util.spec_from_file_location('original_retirement_verifier', verifier_path)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
prior = verifier.verify_retirement(HERE, 'halo-q2-mini-nothink-mtp-20261107-r867', PLAN_SHA)
plan, qualified = prior['plan'], prior['root']
summary_path = HERE / 'task-summary.json'
summary = read(summary_path)
assert summary['plan_sha256'] == PLAN_SHA and summary['complete'] is True
assert summary['requested'] == summary['completed'] == len(plan['evaluation']['jobs']) == 19
assert not summary['missing_or_unfinished'] and summary['harness_changed'] is False
assert summary['thinking'] == 'off' and summary['MTP'] == 'embedded'
assert prior['verified']['original_review_passed'] is True and prior['original_operational_passed'] is True
rows = []
for task, job in zip(summary['tasks'], plan['evaluation']['jobs']):
    assert task['task'] == job['task'] and task['actual_runner_exit_code'] == 0
    trials = [p for p in (qualified / 'q2/benchmark/jobs' / job['job_name']).glob('*__*') if p.is_dir()]
    assert len(trials) == 1 and sha(trials[0] / 'result.json') == task['original_receipt_sha256']
    exception = task['exception']
    kind = exception['exception_type'] if exception else None
    assert kind in [None, 'BadRequestError']
    outcome = 'PASS' if task['passed'] else 'EXCEPTION' if exception else 'FAIL'
    assert task['reasoning_tokens'] == 0
    rows.append(dict(task=task['task'], outcome=outcome, exception_type=kind,
                     task_wall_seconds=task['task_wall_seconds'],
                     command_wall_seconds=task['command_wall_seconds'],
                     PP_tps=task['PP_tps'], TG_tps=task['TG_tps'],
                     MTP_drafted_tokens=task['MTP']['mtp_drafted_tokens'],
                     MTP_accepted_tokens=task['MTP']['mtp_accepted_tokens'], reasoning_tokens=0,
                     original_receipt_sha256=task['original_receipt_sha256']))
counts = {name: sum(r['outcome'] == name for r in rows) for name in ['PASS', 'FAIL', 'EXCEPTION']}
assert counts == {'PASS': 12, 'FAIL': 6, 'EXCEPTION': 1}
assert summary['reward_one'] == counts['PASS'] and summary['exceptions'] == counts['EXCEPTION']
assert summary['all_tasks_passed'] is False
release = read(qualified / 'release.json')
window_seconds = (datetime.fromisoformat(release['released_at']) -
                  datetime.fromisoformat(prior['admission']['at'])).total_seconds()
wall_sum = math.fsum(r['task_wall_seconds'] for r in rows)
assert 0 < wall_sum <= window_seconds
result = dict(schema='lie.original-Mini-final-metadata-projection.v1', projection_verified=True,
              plan_sha256=PLAN_SHA, summary_sha256=sha(summary_path), retirement_verifier_sha256=sha(verifier_path),
              collected_artifact_hashes_verified=prior['verified']['artifact_hashes_verified'],
              strong_sha256=prior['verified']['strong_sha256'], release_sha256=prior['verified']['release_sha256'],
              released_at=release['released_at'], suite_complete=True, all_tasks_passed=False, outcomes=counts,
              operational_integrity_passed=True, external_retirement_passed=True,
              thinking='off', MTP='embedded', reasoning_tokens=0,
              MTP_drafted_tokens=sum(r['MTP_drafted_tokens'] for r in rows),
              MTP_accepted_tokens=sum(r['MTP_accepted_tokens'] for r in rows),
              tasks_with_actual_MTP_drafts=sum(r['MTP_drafted_tokens'] > 0 for r in rows),
              task_wall_sum_seconds=wall_sum, admitted_window_seconds=window_seconds, tasks=rows,
              timing_scope=summary['timing_scope'], canonical_PP_TG_comparison=False,
              raw_interaction_transferred=False, remote_calls=0, new_model_request=False, GPU_used=False,
              future_grant=False)
with (HERE / 'final-summary-projection.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
columns = ['task', 'outcome', 'exception_type', 'task_wall_seconds', 'command_wall_seconds',
           'PP_tps', 'TG_tps', 'MTP_drafted_tokens', 'MTP_accepted_tokens', 'reasoning_tokens']
with (HERE / 'final-task-results.csv').open('x', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows({key: row[key] for key in columns} for row in rows)


def wall(value):
    minutes = int(value // 60)
    return f'{minutes}m{value - minutes * 60:06.3f}s'


block = [
    '<!-- SPDX-License-Identifier: MIT -->',
    '# Original Terminal Bench Mini, no thinking and MTP: R867', '',
    '**Completed: 19/19 tasks, 12 PASS, 6 verifier FAILs and 1 exception.**',
    'Released on 2026-11-07 at 15:18:52 UTC. All792 collected artifact hashes,',
    'independent operational review and both external retirement scans pass.',
    'This verifies complete execution and retirement; the suite does not pass every task.', '',
    'Original Mini/Harbor/tasks/sampling/timeouts remain unchanged, with one attempt',
    'per task. `--thinking off --mtp` uses the embedded predictor. All19 tasks',
    f'have zero reasoning tokens and actual MTP drafts: {result["MTP_drafted_tokens"]} drafted /',
    f'{result["MTP_accepted_tokens"]} accepted tokens in their original task diagnostics.',
    'Draft/acceptance counters do not establish causal throughput or quality gains.', '',
    '| Original task | Native outcome | Task wall time |', '| --- | --- | --- |',
]
block += [f'| {r["task"]} | {r["exception_type"] or r["outcome"]} | {wall(r["task_wall_seconds"])} |' for r in rows]
block += ['', f'Sum of original task wall times: **{wall(wall_sum)}**.',
          f'Admission-to-release scope: **{wall(window_seconds)}**. These are different',
          'timing intervals and include task execution beyond inference. Per-task server',
          'PP/TG diagnostics are retained in the CSV; they are heterogeneous request',
          'measurements, separate from canonical PP2048/TG128 corpus-walk throughput.', '',
          f'Plan SHA256: `{PLAN_SHA}`.',
          f'Strong closure SHA256: `{result["strong_sha256"]}`.',
          f'Release SHA256: `{result["release_sha256"]}`.',
          'Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r867/`, including',
          '`final-summary-projection.json` and `final-task-results.csv`. Original failures',
          'and native task receipts remain unchanged. No retry or future grant.',
          'R848 remains preserved as a separate free-generation trial; these results',
          'do not isolate a causal gain from the HTTP-only relink.', '',
          '## Earlier observations during the run', '']
with (HERE / 'final-report-block.md').open('x') as output:
    output.write('\n'.join(block))
print(json.dumps({k: v for k, v in result.items() if k != 'tasks'}))
