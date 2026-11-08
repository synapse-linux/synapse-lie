# SPDX-License-Identifier: MIT
"""Verify remaining18 retirement and the exact interrupted original Mini chain.

Derived from the qualified R892 original-Mini retirement reader. Its lifecycle,
artifact custody and negative-score semantics are retained; the complete tail
has18 tasks, with the failed native first task bound separately. No remote work,
GPU admission, score rewrite or single-process19-task claim is made.
"""
DERIVED_READER_SHA256 = '8f940867b439069f2f53b9316668c6d1364dcf5e070dc266b030d2549918614b'
import hashlib
import importlib.util
import json
from pathlib import Path

from mini_executor_outcomes import classify

LABEL = 'halo-q2-mini-nothink-mtp-20261108-r893'
PLAN_SHA256 = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'


class NotReady(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def validate(plan, plan_sha, strong, strong_sha, release, release_sha, admission,
             external, verified, review, *, expected_label=LABEL):
    if expected_label == LABEL:
        assert plan_sha == PLAN_SHA256
    assert plan['label'] == expected_label and plan['schema'] == 'synapse-lie.mini-nothink-mtp.v1'
    assert plan['lease_policy'] == 'owner-waived-five-fds' and plan['leases'] == plan['ports'] == []
    assert plan['future_grant'] is False
    argv = plan['server_arguments']
    assert argv.count('--mtp') == 1 and '--model-mtp' not in argv
    for name, value in {'--thinking': 'off', '--context': '262144', '--prefill-chunk': '2048',
                        '--kv-cache-ram-mb': 'auto', '--kv-live-session-cache': 'on'}.items():
        assert argv.count(name) == 1 and argv[argv.index(name) + 1] == value
    e = plan['evaluation']
    assert e['attempts'] == e['concurrency'] == 1 and e['stop_at_first_failure'] is False
    assert len(e['jobs']) == 18 and [r['task'] for r in e['jobs']] == e['selected_tasks']
    assert len(set(e['selected_tasks'])) == 18
    assert verified['passed'] is verified['inventory_verified'] is verified['external_passed'] is True
    assert verified['original_operational_passed'] is verified['original_review_passed'] is True
    assert strong['passed'] is release['passed'] is review['passed'] is True
    assert strong['label'] == release['label'] == expected_label
    assert verified['plan_sha256'] == strong['plan_sha256'] == release['plan_sha256'] == admission['plan_sha256'] == review['plan_sha256'] == plan_sha
    assert verified['strong_sha256'] == strong_sha == release['strong_closure_sha256']
    assert verified['release_sha256'] == release_sha == external['release_sha256']
    assert release['lease_policy'] == admission['lease_policy'] == plan['lease_policy']
    assert strong['future_grant'] is release['future_grant'] is False
    assert type(strong['independent_review_exit_code']) is int and strong['independent_review_exit_code'] == 0
    assert [r['name'] for r in strong['commands']] == ['original-mini-core19']
    assert type(strong['commands'][0]['actual_exit_code']) is int and strong['commands'][0]['actual_exit_code'] == 0
    assert admission['masked_preflights_exit'] == [0, 0]
    assert all(type(v) is int for v in admission['masked_preflights_exit'])
    for k in ('supervisor_pid', 'supervisor_start_ticks'):
        assert type(admission[k]) is int and admission[k] > 0
    assert review['complete'] is True
    for k in ('attempted', 'requested'):
        assert type(review[k]) is int and review[k] == 18
    assert len(review['tasks']) == 18 and [r['task'] for r in review['tasks']] == e['selected_tasks']
    # A native verifier failure/timeout is preserved; operational completion is
    # not an all-tasks-pass claim or a quality promotion of the model.
    for k in ('reward_one', 'exceptions'):
        assert type(review[k]) is int and 0 <= review[k] <= 18
    assert review['reward_one'] == sum(r['passed'] is True for r in review['tasks'])
    assert review['exceptions'] == sum(r['exception_info'] is not None for r in review['tasks'])
    assert review['all_tasks_passed'] is (review['reward_one'] == 18)
    assert type(verified['artifact_hashes_verified']) is int
    assert verified['artifact_hashes_verified'] == len(strong['artifact_hashes']) > 0
    assert strong['container_closure']['owned_containers_remaining'] == []
    assert type(strong['container_closure']['query_actual_exit_code']) is int
    assert strong['container_closure']['query_actual_exit_code'] == 0
    assert external['passed'] is external['model_metadata_unchanged'] is True
    assert external['owned_containers_remaining'] == [] and external['ports_free'] == {}
    assert type(external['container_query_exit']) is int and external['container_query_exit'] == 0
    identities = strong['owned_identities']
    assert identities
    for row in identities:
        assert all(type(row[k]) is int and row[k] > 0 for k in ('pid', 'start_ticks', 'process_group'))
    groups = {str(row['process_group']) for row in identities}
    for scans in (strong['scans'], external['scans']):
        assert len(scans) == 2
        for row in scans:
            assert row['kfd'] == [] and row.get('owned_pids', []) == []
            assert set(row['groups']) == groups and all(v == [] for v in row['groups'].values())
    tail = external['registry_tail']
    remote = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / expected_label
    assert tail['label'] == expected_label and tail['event'] == 'window_release'
    assert tail['owner'] == 'synapse-lie-root' and tail['boot_id'] == plan['boot_id']
    assert tail['future_grant'] is False and tail['receipt'] == str(remote / 'release.json')
    assert tail['receipt_sha256'] == release_sha and tail['strong_closure_sha256'] == strong_sha
    return dict(label=expected_label, plan_sha256=plan_sha, strong_sha256=strong_sha, release_sha256=release_sha,
        boot_id=plan['boot_id'], model_assets=plan['model_assets'], remote_root=str(remote), registry_tail=tail,
        server_sha256=plan['server_sha256'], previous_registry_event=plan['previous_registry_event'],
        supervisor_pid=admission['supervisor_pid'], supervisor_start_ticks=admission['supervisor_start_ticks'],
        owned_identities=identities, original_operational_passed=True,
        original_reward_one=review['reward_one'], original_exceptions=review['exceptions'],
        original_all_tasks_passed=review['all_tasks_passed'], quality_promoted=False,
        live_process_absence_verified_by_this_CPU_function=False, future_grant=False)


def inspect_collected(directory, *, expected_label=LABEL, require_driver=True):
    directory = Path(directory)
    required = ['window-plan.json', 'window-plan.sha256', 'collection-verification.json']
    if require_driver:
        required.append('automatic-result.json')
    root = directory / expected_label
    terminal = ['plan.json', 'admission.json', 'independent-review.json', 'strong-closure.json',
                'release.json', 'external-check.json', 'external-check-exit.json', 'external-check.stderr']
    if not all((directory / n).is_file() for n in required) or not all((root / n).is_file() for n in terminal):
        raise NotReady('Requested remaining18 R893 Mini has not completed verified collection and final local receipt')
    plan_sha = sha(directory / 'window-plan.json')
    assert plan_sha == (directory / 'window-plan.sha256').read_text().strip() == sha(root / 'plan.json')
    if require_driver:
        driver = read(directory / 'automatic-result.json')
        assert type(driver['actual_exit_code']) is int and driver['actual_exit_code'] == 0
        assert driver['plan_sha256'] == plan_sha and driver['requested'] == driver['completed'] == 18
        assert driver['future_grant'] is False
    plan = read(root / 'plan.json')
    strong = read(root / 'strong-closure.json')
    actual = {str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    terminal_additions = {'strong-closure.json', 'release.json', 'external-check.json',
                          'external-check-exit.json', 'external-check.stderr'}
    assert actual == (set(strong['artifact_hashes']) - {'synapse-lie-server'}) | terminal_additions
    for name, pin in strong['artifact_hashes'].items():
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts and relative.suffix not in ('.gguf', '.safetensors')
        f = directory.parents[1] / plan['local_inputs'][name] if name == 'synapse-lie-server' else root / relative
        assert not f.is_symlink() and f.stat().st_size <= plan['collection_limits']['per_file_bytes']
        if name != 'synapse-lie-server':
            assert f.resolve().is_relative_to(root.resolve())
        assert sha(f) == pin, name
    code = read(root / 'external-check-exit.json')['actual_exit_code']
    assert type(code) is int and code == 0
    out = validate(plan, plan_sha, strong, sha(root / 'strong-closure.json'), read(root / 'release.json'),
        sha(root / 'release.json'), read(root / 'admission.json'), read(root / 'external-check.json'),
        read(directory / 'collection-verification.json'), read(root / 'independent-review.json'), expected_label=expected_label)
    out['local_terminal_receipt_sha256'] = {n: sha(root / n) for n in terminal}
    out['collection_verification_sha256'] = sha(directory / 'collection-verification.json')
    return out


FIRST_LABEL = 'halo-q2-mini-nothink-mtp-20261108-r891'
FIRST_PLAN_SHA256 = '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
FIRST_READER_SHA256 = 'e5954c3d33bb7adcdeaa8b072db97519fb200e30ad74aad2da0512c585200bfa'
FIRST_TASK = 'break-filter-js-from-html'


def validate_split(first, tail, first_plan, tail_plan, decision):
    """Combine distinct original coverage while keeping both review outcomes."""
    assert type(first['completed_original_tasks']) is int and first['completed_original_tasks'] == 1
    assert first['original_operational_passed'] is False
    assert first['original_review_stays_failed'] is True
    assert first_plan['label'] == FIRST_LABEL and tail_plan['label'] == LABEL
    assert tail['label'] == LABEL and tail['plan_sha256'] == PLAN_SHA256
    continuation = tail_plan['continuation']
    assert continuation['previous_label'] == FIRST_LABEL
    assert continuation['previous_plan_sha256'] == FIRST_PLAN_SHA256
    assert type(continuation['previous_completed']) is int and continuation['previous_completed'] == 1
    assert type(continuation['previous_passed']) is int and continuation['previous_passed'] == 0
    assert continuation['previous_task_not_retried'] == FIRST_TASK
    assert continuation['previous_collection_sha256'] == first['collection_sha256']
    assert continuation['previous_summary_sha256'] == first['summary_sha256']
    assert continuation['original_quality_verdict_preserved'] is True
    assert continuation['fresh_server_process'] is True
    assert continuation['single_continuous_19_task_run'] is False
    original = first_plan['evaluation']['selected_tasks']
    remaining = tail_plan['evaluation']['selected_tasks']
    assert len(original) == len(set(original)) == 19 and original[0] == FIRST_TASK
    assert remaining == original[1:] == continuation['remaining_tasks'] == first['remaining_tasks']
    assert FIRST_TASK not in remaining
    for name in ('server_sha256', 'server_arguments', 'server_build_proof_sha256',
                 'benchmark_source', 'benchmark_source_manifest', 'harbor_original_sources',
                 'harbor_executable_sha256', 'admission_request', 'admission_cache_reuse_steps',
                 'model_assets', 'boot_id', 'inference_profile'):
        assert first_plan[name] == tail_plan[name], name
    assert tail_plan['previous_registry_event'] == first['registry_tail']
    assert tail_plan['previous_strong_sha256'] == first['strong_sha256']
    assert tail_plan['previous_registry_event']['receipt_sha256'] == first['release_sha256']
    assert decision['classification'] == 'one_decode_cancellation_at_native_agent_timeout'
    assert decision['native_passed'] is False and decision['native_exception_type'] == 'AgentTimeoutError'
    assert decision['quality_verdict_changed'] is decision['counters_rewritten'] is False
    assert decision['original_failed_calls'] == dict(prefill=0, decode=1)
    return dict(unique_original_tasks=19, first_completed=1, continuation_completed=18,
        original_order=original, first_task_retried=False, process_scopes=2,
        single_continuous_19_task_run=False, original_first_operational_review_passed=False,
        continuation_operational_review_passed=True, all_original_operational_reviews_passed=False,
        reward_one=tail['original_reward_one'], exceptions=tail['original_exceptions']+1,
        all_tasks_passed=False, quality_promoted=False, native_first_timeout_preserved=True)


def bind_collected(directory):
    """Return the latest retired tail only after exact1+18 coverage is proved."""
    directory = Path(directory)
    # This fails before hashes/imports/remote work while the live Mini is pending.
    tail = inspect_collected(directory)
    root = directory / LABEL
    first_directory = directory.parent / FIRST_LABEL
    source = directory / 'predecessor.py'
    assert sha(source) == FIRST_READER_SHA256
    spec = importlib.util.spec_from_file_location('pinned_partial_Mini_reader', source)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    first = reader.bind_collected(first_directory)
    first_root = first_directory / FIRST_LABEL
    first_plan = read(first_directory / 'window-plan.json')
    tail_plan = read(directory / 'window-plan.json')
    qualification = read(first_directory / 'native-timeout-qualification.json')
    assert sha(first_directory / 'native-timeout-qualification.json') == tail_plan['continuation']['previous_native_timeout_qualification_sha256']
    assert qualification['policy']['sha256'] == sha(Path(__file__).with_name('mini_executor_outcomes.py'))
    assert tail_plan['executor_outcome_policy_sha256'] == qualification['policy']['sha256']
    assert tail_plan['staged_sha256']['executor_outcomes.py'] == qualification['policy']['sha256']
    native = read(first_root / 'q2/session.json')['task_results']
    assert len(native) == 1 and native[0]['task'] == FIRST_TASK
    decision = classify(read(first_root / 'q2' / (FIRST_TASK+'-before.json')),
                        read(first_root / 'q2' / (FIRST_TASK+'-after.json')), native[0])
    assert decision == qualification['posthoc_decision']
    combined = validate_split(first, tail, first_plan, tail_plan, decision)
    session = read(root / 'q2/session.json')
    assert len(session['task_results']) == 18 and session['actual_exit_code'] == 0
    # Recompute the saved cancellation classification for every original task;
    # failures cannot be hidden by changing only a success marker.
    for index, task in enumerate(tail_plan['evaluation']['selected_tasks']):
        native = session['task_results'][index]
        assert native['task'] == task
        trial_paths = list((root/'q2/benchmark/jobs'/tail_plan['evaluation']['jobs'][index]['job_name']).glob('*__*/result.json'))
        assert len(trial_paths) == 1 and sha(trial_paths[0]) == native['result_sha256']
        raw = read(trial_paths[0])
        assert raw['task_name'] in (task, 'terminal-bench/'+task) and raw.get('finished_at')
        rewards = (raw.get('verifier_result') or {}).get('rewards') or {}
        assert native['rewards'] == rewards and native['exception_info'] == raw.get('exception_info')
        assert native['passed'] is (rewards.get('reward') == 1 and raw.get('exception_info') is None)
        outcome = classify(read(root / 'q2' / (task+'-before.json')),
                           read(root / 'q2' / (task+'-after.json')), native)
        assert native['executor_outcome'] == outcome
    tail.update(combined_original_Mini=combined,
        first_failed_window_binding=first,
        original_canonical_predecessor_event=first_plan['previous_registry_event'],
        whole_original_Mini_was_one_process=False, GPU_admission=False)
    return tail
