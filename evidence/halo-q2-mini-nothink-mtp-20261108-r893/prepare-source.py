# SPDX-License-Identifier: MIT
"""Continue only the unattempted original tasks; retain the native first failure."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
OLD = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r891'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


assert not (H / 'plan-draft.json').exists()
verification = read(OLD / 'collection-verification.json')
qualification = read(OLD / 'native-timeout-qualification.json')
assert verification['passed'] and verification['external_passed']
assert qualification['passed'] and qualification['original_failed_receipts_unchanged']
summary = read(OLD / 'task-summary.json')
assert summary['completed'] == 1 and summary['requested'] == 19
assert summary['tasks'][0]['task'] == 'break-filter-js-from-html'
assert summary['tasks'][0]['passed'] is False
assert summary['tasks'][0]['exception']['exception_type'] == 'AgentTimeoutError'
same = ['common.py', 'external-check.py', 'q2_process.py', 'trial_result.py',
        'launch-window.py', 'read-status.py', 'collect.py', 'artifact.py',
        'normal-build-binding.json']
for name in same:
    (H / name).write_bytes((OLD / name).read_bytes())
(H / 'executor_outcomes.py').write_bytes((R / 'tools/qualification/mini_executor_outcomes.py').read_bytes())

session = (OLD / 'session.py').read_text()
session = replace(session, 'import common\n', 'import common\nimport executor_outcomes\n')
session = replace(session,
    "        assert not any(x['failed_calls']for x in value['diagnostics']['canonical_phase_deltas'].values()),'Executor failure; stop GPU workload'",
    "        value['executor_outcome']=executor_outcomes.classify(before,after,value)\n        save()")
(H / 'session.py').write_text(session)
review = (OLD / 'review.py').read_text()
review = replace(review, '    from trial_result import result\n',
    '    from trial_result import result\n    import executor_outcomes\n')
review = replace(review,
    "        assert not any(v['failed_calls']for v in audit['canonical_phase_deltas'].values())",
    "        before=json.loads((root/'q2'/(job['task']+'-before.json')).read_bytes())\n"
    "        after=json.loads((root/'q2'/(job['task']+'-after.json')).read_bytes())\n"
    "        outcome=executor_outcomes.classify(before,after,value)\n"
    "        assert session['task_results'][index]['executor_outcome']==outcome")
review = replace(review, "    assert len(tasks)==19 and session['actual_exit_code']==0",
    "    assert len(tasks)==18 and len(session['task_results'])==18 and session['actual_exit_code']==0")
review = replace(review, 'attempted=19,requested=19', 'attempted=18,requested=18')
(H / 'review.py').write_text(review)
runner = (OLD / 'window-runner.py').read_text()
runner = replace(runner,
    "    if len(jobs) != 19 or [j['task'] for j in jobs] != e['selected_tasks'] or len(set(e['selected_tasks'])) != 19:",
    "    if len(jobs) != 18 or [j['task'] for j in jobs] != e['selected_tasks'] or len(set(e['selected_tasks'])) != 18:")
runner = replace(runner, "        raise ValueError('Original Core-19 coverage differs')",
    "        raise ValueError('Original remaining-18 coverage differs')\n"
    "    expected = p['continuation']['remaining_tasks']\n"
    "    if e['selected_tasks'] != expected or 'break-filter-js-from-html' in expected:\n"
    "        raise ValueError('Continuation would retry or change the retained task order')")
runner = replace(runner, 'lie-q2-mini-mtp-r891-', 'lie-q2-mini-mtp-r893-')
(H / 'window-runner.py').write_text(runner)
functions = lambda s: {n.name: ast.dump(n) for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
a,b = functions((OLD / 'window-runner.py').read_text()),functions(runner)
assert a.keys() == b.keys() and {n for n in a if a[n] != b[n]} == {'validate'}
summary_source = (OLD / 'make-summary.py').read_text().replace('==19', '==18').replace('requested=19', 'requested=18')
(H / 'make-summary.py').write_text(summary_source)

p = read(OLD / 'window-plan.json')
for key in ('local_validation', 'previous_local_attempt'):
    p.pop(key, None)
p['label'] = H.name
p['evaluation']['jobs'] = p['evaluation']['jobs'][1:]
for job in p['evaluation']['jobs']:
    job['job_name'] = job['job_name'].replace('r891-', 'r893-')
p['evaluation']['selected_tasks'] = [j['task'] for j in p['evaluation']['jobs']]
assert p['evaluation']['selected_tasks'] == summary['missing_or_unfinished']
p['evaluation']['tasks_per_model'] = 18
p['evaluation']['diagnostic_subset_not_full_score'] = True
p['continuation'] = dict(previous_label=OLD.name, previous_plan_sha256=sha(OLD / 'window-plan.json'),
    previous_completed=1, previous_passed=0, previous_task_not_retried='break-filter-js-from-html',
    previous_summary_sha256=sha(OLD / 'task-summary.json'),
    previous_collection_sha256=sha(OLD / 'collection-verification.json'),
    previous_native_timeout_qualification_sha256=sha(OLD / 'native-timeout-qualification.json'),
    remaining_tasks=p['evaluation']['selected_tasks'], fresh_server_process=True,
    original_quality_verdict_preserved=True, single_continuous_19_task_run=False)
p['scope'] = ('Original Mini continuation: only the remaining18 unattempted Core-19 tasks, original order, '
    'C1/one attempt, thinking OFF and embedded MTP ON. Preserve R891 task1 native timeout and original '
    'failed operational review. Fresh process, same saved qualified R886 server and original Mini/Harbor, '
    'sampling, verifiers, timeouts, cache and admission probes. Our orchestration classifies only one '
    'contract-verified decode cancellation at a native AgentTimeoutError with a healthy quiescent owner; '
    'all other executor faults still refuse. No Harbor/numerical/default patch or task retry. '
    'Owned strong closure/release/external checks; standing owner-waived FDs/ports; no future grant.')
p['owner_direction'] = p['scope']
p['executor_outcome_policy_sha256'] = sha(H / 'executor_outcomes.py')
p['local_inputs']['executor_outcomes.py'] = str((H / 'executor_outcomes.py').relative_to(R))
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H / name).relative_to(R))
    p['staged_sha256'][name] = sha(R / p['local_inputs'][name])
p['runner_source_sha256'] = sha(H / 'window-runner.py')
assert p['server_sha256'] == sha(R / p['local_inputs']['synapse-lie-server'])
(H / 'plan-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
record = dict(passed=True, GPU_used=False, admitted=False, remote_stage=False,
    original_harness_pins_identical=True, unchanged_helpers=same,
    unchanged_helper_sha256={n:sha(H/n) for n in same},
    server_sha256=p['server_sha256'], normal_build_binding_sha256=sha(H/'normal-build-binding.json'),
    original_failure_preserved=True, source_sha256={n:sha(H/n) for n in same}, future_grant=False)
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True,remaining_tasks=18,first_task_retried=False,server_changed=False,GPU_used=False)))
