# SPDX-License-Identifier: MIT
"""Bind a collected symmetric link to future route checks; no network or launch."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent
LABEL = 'lie-q8-weight-hint-symmetric-build-20261107-r868'
LEAF = 'lie_hip_qwen_q8_cu_mode_enqueue'
ROLES = {'bench', 'server', 'captured'}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def within(root, name):
    path = root / name
    assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), name
    assert path.is_file(), name
    return path


def release_contract(plan, strong, release, plan_sha256):
    # The host builder's release schema omits label. Identity is bound by its
    # exact plan hash, strong receipt and independently checked registry event.
    assert set(release) == {'passed', 'plan_sha256', 'strong_closure_sha256',
                            'released_at', 'future_grant', 'lease_policy'}
    assert plan['label'] == strong['label'] == LABEL
    assert release['plan_sha256'] == strong['plan_sha256'] == plan_sha256
    assert release['lease_policy'] == plan['lease_policy']
    assert release['future_grant'] is False and release['passed'] is True
    assert isinstance(release['released_at'], str)


def proof_contract(proof, contract, tests_xml):
    """A CPU fixture can exercise this contract without claiming a real link."""
    for key, count in [('actual_CTests', 31), ('actual_C17_units', 10),
                       ('actual_host_only_HIP_units', 2), ('model_numerical_HIP_units_compiled', 0)]:
        assert type(proof[key]) is int and proof[key] == count, key
    for key in ['passed', 'executor_and_all_parent_archives_unchanged', 'shared_C17_boundary',
                'same_bench_server_captured_composition', 'symmetric_real_owner_path',
                'current_HTTP_context_fix_preserved', 'all39_selected_images_exact', 'all40_images_shared']:
        assert proof[key] is True, key
    for key in ['GPU_used', 'model_inference', 'actual_loaded_module_verified',
                'actual_model_selection_verified', 'model_performance_measured',
                'normal_default_changed', 'future_grant']:
        assert proof[key] is False, key
    assert proof['numerical_leaf_wrap'] == contract['leaf_wrap'] == LEAF
    assert contract['matched_real_C17_owner'] is True
    assert contract['numerical_recompilation'] is contract['model_executor_recompilation'] is False
    assert proof['HTTP_response_object'] == contract['qualified_HTTP_response_object']
    for key in ['candidate_object_sha256', 'candidate_image_sha256', 'candidate_symbol', 'source_sha256']:
        assert proof[key] == contract[key], key
    expected_images = Counter(contract['parent_image_sha256']) + Counter([contract['candidate_image_sha256']])
    assert sum(expected_images.values()) == 40 and set(proof['binaries']) == ROLES
    assert set(proof['link_commands']) == ROLES
    for role, row in proof['binaries'].items():
        assert row['images']['images'] == 40
        assert Counter(row['images']['sha256_counts']) == expected_images
        argv = proof['link_commands'][role]['argv']
        assert argv.count('-Wl,--wrap=' + LEAF) == 1
        assert '-Wl,--wrap=lie_hip_qwen_q8_vector_k_cooperative_automatic' not in argv
    tests = ET.fromstring(tests_xml).findall('.//testcase')
    names = {'q8-hint-model-actual-key'} | {
        f'q8-hint-model-{mode}-{setting}-{failure}'
        for mode in ['normal', 'sanitized']
        for setting in ['unset', '0', '1', 'invalid', 'empty']
        for failure in ['ready', 'failed-parent', 'failed-hint']}
    assert len(tests) == 31 and {t.get('name') for t in tests} == names
    assert all(t.find(tag) is None for t in tests for tag in ['failure', 'error', 'skipped'])
    commands = proof['commands']
    expected = {'bind-host-key', 'configure', 'compile-host', 'CTest'} | {
        action + '-' + role for action in ['link', 'fatbin', 'metadata'] for role in ROLES}
    assert len(commands) == len(expected) and {c['name'] for c in commands} == expected
    assert all(c['actual_exit_code'] == 0 for c in commands)
    metadata = next(c for c in commands if c['name'] == 'metadata-captured')
    assert Path(metadata['argv'][0]).name == Path(proof['binaries']['captured']['path']).name
    assert metadata['argv'][1:] == ['--suite', 'core', '--build-info']


def intake(directory=BUILD):
    directory = Path(directory)
    plan_path = directory / 'masked-build-plan.json'
    plan = read(plan_path)  # No receipt means no binding, even if a build is planned.
    assert plan['label'] == LABEL and plan['schema'] == 'synapse-lie.q8-weight-hint-symmetric-build.v1'
    verified = read(directory / 'verification.json')
    assert verified['passed'] is verified['external_passed'] is verified['full_build_outputs_collected'] is True
    assert verified['GPU_masked'] is True and verified['future_grant'] is False
    assert verified['model_inference'] is verified['actual_GPU_qualification'] is False
    driver = read(directory / 'actual-masked-build-driver-result.json')
    assert driver['actual_child_exit_code'] == 0 and driver['timeout'] is False and driver['error'] is None
    root = directory / LABEL
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert sha(root / 'plan.json') == sha(plan_path) == strong['plan_sha256'] == release['plan_sha256']
    release_contract(plan, strong, release, sha(plan_path))
    assert strong['passed'] is release['passed'] is True
    assert strong['future_grant'] is release['future_grant'] is False
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256']
    assert verified['artifact_hashes_verified'] == len(strong['artifact_hashes']) > 0
    actual_files = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    assert actual_files == set(strong['artifact_hashes']) | {'strong-closure.json', 'release.json'}
    # Use the actual sealed inventory size, not R863's obsolete fixed count870.
    for name, pin in strong['artifact_hashes'].items():
        assert sha(within(root, name)) == pin, name
    review = read(root / 'independent-review.json')
    assert review['passed'] is True and review['plan_sha256'] == sha(plan_path)
    workspace = root / 'workspace'
    proof_path = workspace / 'build/build-receipt.json'
    proof = read(proof_path)
    contract = read(workspace / 'contract.json')
    assert sha(workspace / 'contract.json') == sha(directory / 'contract.json')
    proof_contract(proof, contract, (workspace / 'build/tests.xml').read_bytes())
    assert proof['commands'] == read(workspace / 'build/commands.json')
    assert review['binaries'] == proof['binaries'] and review['actual_CTests'] == 31
    for role, row in proof['binaries'].items():
        assert sha(within(workspace, row['path'])) == row['sha256'], role
    external = read(directory / 'external-check.json')
    assert read(directory / 'external-check-exit.json')['actual_exit_code'] == 0
    for key in ['passed', 'boot_matches', 'receipts_match', 'model_metadata_unchanged']:
        assert external[key] is True, key
    assert external['ports_free'] == {str(port): True for port in plan['ports']}
    assert external['release_sha256'] == verified['release_sha256']
    groups = {str(i['process_group']) for i in strong['owned_identities']}
    assert groups and len(strong['scans']) == len(external['scans']) == 2
    for scan in strong['scans'] + external['scans']:
        assert set(scan['groups']) == groups and not any(scan['groups'].values()) and not scan['kfd']
    assert all(not s['owned_pids'] for s in external['scans'])
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == LABEL and tail['boot_id'] == plan['boot_id']
    assert tail['receipt_sha256'] == verified['release_sha256']
    assert tail['strong_closure_sha256'] == verified['strong_sha256'] and tail['future_grant'] is False
    return dict(schema='lie.q8-symmetric-route-build-binding.v1', passed=True,
                build_plan_sha256=sha(plan_path), build_proof_sha256=sha(proof_path),
                strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
                artifact_hashes_verified=len(strong['artifact_hashes']),
                captured_client=proof['binaries']['captured'],
                captured_client_local_path=str(workspace / proof['binaries']['captured']['path']),
                preflight_identity=read(workspace / 'build/metadata-captured.stdout'),
                previous_registry_event=tail, actual_new_link_verified=True,
                actual_new_model_route_verified=False, performance_assessed=False,
                ready_for_GPU_admission=False, fresh_live_gate_required=True,
                remote_calls=0, GPU_used=False, new_run_id_reserved=False, future_grant=False)


if __name__ == '__main__':
    result = intake()
    with (HERE / 'actual-build-binding.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(result))
