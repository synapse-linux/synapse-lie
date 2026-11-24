# SPDX-License-Identifier: MIT
"""Bind the failed, collected and externally retired first-task window honestly."""
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def bind_collected(prior):
    p = read(prior / 'window-plan.json')
    assert sha(prior / 'window-plan.json') == '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
    v = read(prior / 'collection-verification.json')
    assert v['passed'] is True and v['inventory_verified'] is True and v['external_passed'] is True
    assert v['original_operational_passed'] is False and v['original_review_passed'] is False
    root = prior / p['label']
    strong, release, external = (read(root / n) for n in ('strong-closure.json', 'release.json', 'external-check.json'))
    assert sha(root / 'strong-closure.json') == v['strong_sha256'] == 'ce7b6f38f21e22982ef9db363e1c0dae97cd45e014b13ea6bd286507978cd8bd'
    assert sha(root / 'release.json') == v['release_sha256'] == '83a1f35f0887b04b8c863c55b99541a4ad8f9532536653fe2ca01156a8585b14'
    assert strong['passed'] is False and release['passed'] is False and release['future_grant'] is False
    assert release['strong_closure_sha256'] == v['strong_sha256']
    assert external['passed'] is True and external['model_metadata_unchanged'] is True
    assert external['owned_containers_remaining'] == [] and external['container_query_exit'] == 0
    assert len(external['scans']) == 2
    for scan in external['scans']:
        assert scan['owned_pids'] == [] and scan['kfd'] == [] and not any(scan['groups'].values())
    metadata = read(prior / 'collection-preflight.stdout')
    for name, expected in metadata['terminal_sha256'].items():
        assert sha(root / name) == expected, name
    assert len(strong['artifact_hashes']) == v['artifact_hashes_verified'] == 308
    for name, expected in strong['artifact_hashes'].items():
        source = prior.parents[1] / p['local_inputs'][name] if name == 'synapse-lie-server' else root / name
        assert sha(source) == expected, name
    summary = read(prior / 'task-summary.json')
    assert summary['completed'] == 1 and summary['reward_one'] == 0 and summary['exceptions'] == 1
    assert summary['tasks'][0]['task'] == 'break-filter-js-from-html'
    assert summary['tasks'][0]['exception']['exception_type'] == 'AgentTimeoutError'
    admission = read(root / 'admission.json')
    qualification = read(prior / 'native-timeout-qualification.json')
    assert qualification['passed'] and qualification['original_failed_receipts_unchanged']
    remote_root = str(Path(external['registry_tail']['receipt']).parent)
    return dict(boot_id=p['boot_id'], model_assets=p['model_assets'], remote_root=remote_root,
        registry_tail=external['registry_tail'], strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'], external_sha256=sha(root / 'external-check.json'),
        supervisor_pid=admission['supervisor_pid'], supervisor_start_ticks=admission['supervisor_start_ticks'],
        owned_identities=strong['owned_identities'], original_operational_passed=False,
        original_review_stays_failed=True, completed_original_tasks=1, remaining_tasks=summary['missing_or_unfinished'],
        collection_sha256=sha(prior / 'collection-verification.json'),
        summary_sha256=sha(prior / 'task-summary.json'), future_grant=False)
