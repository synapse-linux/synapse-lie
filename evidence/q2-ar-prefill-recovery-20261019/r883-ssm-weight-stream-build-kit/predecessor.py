# SPDX-License-Identifier: MIT
"""Require the original normal-Q8 build's verified collection before freezing."""
import hashlib
import json
from pathlib import Path

LABEL = 'lie-q8-weight-hint-normal-build-20261107-r874'


class NotReady(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def validate(plan, plan_sha, strong, strong_sha, release, release_sha, admission,
             external, verified, driver, review):
    assert plan['label'] == LABEL and plan['schema'] == 'synapse-lie.q8-weight-hint-normal-build.v1'
    assert len(plan_sha) == 64 and all(c in '0123456789abcdef' for c in plan_sha)
    assert plan.get('test_fixture_only_not_admission') is not True
    assert plan['future_grant'] is False and plan['GPU_masked'] is True
    assert plan['model_inference'] is plan['model_payload_access'] is plan['remote_installation'] is False
    assert plan['normal_artifact_promoted'] is False
    assert plan['lease_policy'] == 'owner-waived-five-fds' and plan['leases'] == [] and plan['ports'] == []
    assert verified['passed'] is True and verified['full_build_outputs_collected'] is True
    assert verified['external_passed'] is True and verified['actual_GPU_qualification'] is False
    assert verified['strong_sha256'] == strong_sha == release['strong_closure_sha256']
    assert verified['release_sha256'] == release_sha == external['release_sha256']
    assert strong['plan_sha256'] == release['plan_sha256'] == admission['plan_sha256'] == review['plan_sha256'] == plan_sha
    assert strong['label'] == LABEL and strong['passed'] is release['passed'] is review['passed'] is True
    assert strong['future_grant'] is release['future_grant'] is False
    assert strong['GPU_masked'] is admission['GPU_masked'] is True
    assert strong['model_inference'] is admission['model_inference'] is False
    assert review['model_inference'] is review['GPU_used'] is review['actual_GPU_launch_verified'] is False
    assert review['normal_artifact_promoted'] is review['future_grant'] is False
    assert type(review['actual_CTests']) is int and review['actual_CTests'] == 38
    assert review['actual_normal_clients_linked'] is True and review['all38_original_device_images_exact'] is True
    assert release['lease_policy'] == admission['lease_policy'] == plan['lease_policy']
    assert type(driver['actual_child_exit_code']) is int and driver['actual_child_exit_code'] == 0
    assert driver['timeout'] is False and driver['error'] is None
    assert type(verified['artifact_hashes_verified']) is int
    assert verified['artifact_hashes_verified'] == len(strong['artifact_hashes']) > 0
    assert [row['role'] for row in strong['commands']] == ['build', 'review']
    assert all(type(row['actual_exit_code']) is int and row['actual_exit_code'] == 0 for row in strong['commands'])
    for key in ('supervisor_pid', 'supervisor_start_ticks'):
        assert type(admission[key]) is int and admission[key] > 0
    identities = strong['owned_identities'];assert identities
    for row in identities:
        assert all(type(row[key]) is int and row[key] > 0 for key in ('pid', 'start_ticks', 'process_group'))
    groups = {str(row['process_group']) for row in identities}
    for scans in (strong['scans'], external['scans']):
        assert len(scans) == 2
        for row in scans:
            assert row['kfd'] == [] and set(row['groups']) == groups
            assert all(value == [] for value in row['groups'].values())
            assert row.get('owned_pids', []) == []
    assert external['passed'] is external['boot_matches'] is external['receipts_match'] is True
    assert external['model_metadata_unchanged'] is True and external['ports_free'] == {}
    tail = external['registry_tail']
    expected = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / LABEL
    assert tail['label'] == LABEL and tail['event'] == 'window_release'
    assert tail['boot_id'] == plan['boot_id'] and tail['owner'] == 'synapse-lie-root'
    assert tail['future_grant'] is False and tail['receipt'] == str(expected / 'release.json')
    assert tail['receipt_sha256'] == release_sha and tail['strong_closure_sha256'] == strong_sha
    return dict(label=LABEL, plan_sha256=plan_sha, strong_sha256=strong_sha, release_sha256=release_sha,
        boot_id=plan['boot_id'], registry_tail=tail, remote_root=str(expected),
        supervisor_pid=admission['supervisor_pid'], supervisor_start_ticks=admission['supervisor_start_ticks'],
        owned_identities=identities, original_operational_passed=True,
        live_process_absence_verified_by_this_CPU_function=False, future_grant=False)


def bind_collected(directory):
    directory = Path(directory)
    if not (directory / 'verification.json').is_file():
        raise NotReady('Original normal-Q8 build has not completed verified collection')
    required = ['masked-build-plan.json', 'masked-build-plan.sha256',
                'actual-masked-build-driver-result.json', 'external-check.json', 'external-check-exit.json']
    root = directory / LABEL
    terminal = ('plan.json', 'strong-closure.json', 'release.json', 'admission.json', 'independent-review.json')
    if not all((directory / n).is_file() for n in required) or not all((root / n).is_file() for n in terminal):
        raise NotReady('Original normal-Q8 terminal receipt set is incomplete')
    plan_sha = sha(directory / 'masked-build-plan.json')
    assert plan_sha == (directory / 'masked-build-plan.sha256').read_text().strip() == sha(root / 'plan.json')
    assert type(read(directory / 'external-check-exit.json')['actual_exit_code']) is int
    assert read(directory / 'external-check-exit.json')['actual_exit_code'] == 0
    strong = read(root / 'strong-closure.json')
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    assert actual == set(strong['artifact_hashes']) | {'strong-closure.json', 'release.json'}
    # The original collector already rejects models/oversized transfers. Check
    # custody again locally; never treat a green marker as the artifact proof.
    for name in strong['artifact_hashes']:
        relative = Path(name);path = root / relative
        assert not relative.is_absolute() and '..' not in relative.parts and str(relative) == name
        assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
        assert relative.suffix not in ('.gguf', '.safetensors') and path.stat().st_size <= 128 * 1024**2
    for name, pin in strong['artifact_hashes'].items():
        assert sha(root / name) == pin, name
    prior = validate(read(root / 'plan.json'), plan_sha, strong, sha(root / 'strong-closure.json'),
        read(root / 'release.json'), sha(root / 'release.json'), read(root / 'admission.json'),
        read(directory / 'external-check.json'), read(directory / 'verification.json'),
        read(directory / 'actual-masked-build-driver-result.json'), read(root / 'independent-review.json'))
    prior['local_terminal_receipt_sha256'] = {name: sha(root / name) for name in terminal}
    prior['collection_verification_sha256'] = sha(directory / 'verification.json')
    return prior
