# SPDX-License-Identifier: MIT
"""Read collected original Mini retirement; failed task scores remain failed."""
import hashlib
import json
from pathlib import Path

LABEL = 'halo-q2-mini-nothink-mtp-20261108-r891'
PLAN_SHA256 = '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'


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
    assert len(e['jobs']) == 19 and [r['task'] for r in e['jobs']] == e['selected_tasks']
    assert len(set(e['selected_tasks'])) == 19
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
        assert type(review[k]) is int and review[k] == 19
    assert len(review['tasks']) == 19 and [r['task'] for r in review['tasks']] == e['selected_tasks']
    # A native verifier failure/timeout is preserved; operational completion is
    # not an all-tasks-pass claim or a quality promotion of the model.
    for k in ('reward_one', 'exceptions'):
        assert type(review[k]) is int and 0 <= review[k] <= 19
    assert review['reward_one'] == sum(r['passed'] is True for r in review['tasks'])
    assert review['exceptions'] == sum(r['exception_info'] is not None for r in review['tasks'])
    assert review['all_tasks_passed'] is (review['reward_one'] == 19)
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
        raise NotReady('Requested R891 Mini has not completed verified collection and final local receipt')
    plan_sha = sha(directory / 'window-plan.json')
    assert plan_sha == (directory / 'window-plan.sha256').read_text().strip() == sha(root / 'plan.json')
    if require_driver:
        driver = read(directory / 'automatic-result.json')
        assert type(driver['actual_exit_code']) is int and driver['actual_exit_code'] == 0
        assert driver['plan_sha256'] == plan_sha and driver['requested'] == driver['completed'] == 19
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


def bind_collected(directory):
    return inspect_collected(directory)
