# SPDX-License-Identifier: MIT
"""Freeze Mini after verified retirement, preserving the failed R785 review."""
import copy
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
PRIOR = H.parent / 'q2-ar-prefill-recovery-20261019/r785-attention-uniform-keys-normal-model256k'
WANT = '7404d42fb4e72748f6110a397c73974ac27da1931331cbe5f06c1889b13de7a7'
STRONG = '56c63ffec67d5e492625e77f3ff83c2ffb2af65127789400000d0b10a06ef15f'
RELEASE = '29512755f96cfd70b0f508df39983011bdeda163a89f0155338d2334cc04a738'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(verification, external, strong, release, review):
    assert verification['passed'] is False and verification['actual_launch_exit'] == 1
    assert verification['artifact_hashes_verified'] == 148
    assert verification['external_passed'] is True and external['passed'] is True
    assert verification['strong_sha256'] == STRONG
    assert verification['release_sha256'] == external['release_sha256'] == RELEASE
    assert strong['plan_sha256'] == release['plan_sha256'] == review['plan_sha256'] == WANT
    assert strong['passed'] is False and release['passed'] is False and review['passed'] is False
    assert strong['independent_review_exit_code'] == 1
    assert strong['error'] == "RuntimeError('independent reviewer exited 1')"
    assert strong['observer_error'] is None
    assert strong['future_grant'] is False and release['future_grant'] is False
    assert release['strong_closure_sha256'] == STRONG
    assert review['error'] == 'AssertionError()'
    assert "p['candidate_is_normal_default']is False" in review['traceback']
    assert external['boot_matches'] is True and external['model_metadata_unchanged'] is True
    assert external['receipts_match'] is True
    tail = external['registry_tail']
    assert tail['event'] == 'window_release'
    assert tail['receipt_sha256'] == RELEASE and tail['strong_closure_sha256'] == STRONG
    assert len(strong['artifact_hashes']) == 148 and len(strong['owned_identities']) == 9
    expected = {str(row['process_group']) for row in strong['owned_identities']}
    for scans, independent in ((strong['scans'], False), (external['scans'], True)):
        assert len(scans) == 2
        for row in scans:
            assert row['kfd'] == [] and set(row['groups']) == expected
            assert all(members == [] for members in row['groups'].values())
            if independent:
                assert row['owned_pids'] == []


def readiness():
    root = PRIOR / 'lie-q2-attention-uniform-keys-normal-model256k-20261106-r785'
    read = lambda path: json.loads(path.read_bytes())
    assert sha(PRIOR / 'window-plan.json') == sha(root / 'plan.json') == WANT
    assert sha(root / 'strong-closure.json') == STRONG
    assert sha(root / 'release.json') == RELEASE
    verification = read(PRIOR / 'verification.json')
    external = read(PRIOR / 'external-check.json')
    strong, release, review = (read(root / name) for name in
                              ('strong-closure.json', 'release.json', 'independent-review.json'))
    validate(verification, external, strong, release, review)
    case_proof = []
    for i, spec in enumerate(read(root / 'plan.json')['case_specs']):
        name = f"{i}-{spec['name']}"
        result = read(root / (name + '-exit.json'))
        case_review = read(root / (name + '-case-review.json'))
        assert result['actual_exit_code'] == result['model_exit_code'] == 0
        assert result['error'] is None and result['model_timed_out'] is False
        assert result['independent_case_review_exit'] == 0
        assert case_review['case'] == spec['name']
        for suffix in ('-exit.json', '-case-review.json'):
            assert sha(root / (name + suffix)) == strong['artifact_hashes'][name + suffix]
        case_proof.append(dict(name=name, actual_exit_code=0, case_review_passed=True))
    assert len(case_proof) == 8
    refusals = []
    defects = [('unverified_release', 0, 'external_passed', False),
               ('missing_inventory', 0, 'artifact_hashes_verified', 147),
               ('failed_external', 1, 'passed', False),
               ('changed_model', 1, 'model_metadata_unchanged', False),
               ('observer_failure', 2, 'observer_error', 'error'),
               ('different_failure', 2, 'independent_review_exit_code', 2),
               ('wrong_release', 3, 'strong_closure_sha256', '0' * 64)]
    for label, index, key, value in defects:
        values = copy.deepcopy([verification, external, strong, release, review])
        values[index][key] = value
        try:
            validate(*values)
        except AssertionError:
            refusals.append(label)
        else:
            raise AssertionError('Invalid retirement accepted: ' + label)
    proof = dict(passed=True, readiness_kind='verified_retirement_not_performance_acceptance',
                 predecessor_review_passed=False, predecessor_failure_preserved=True,
                 prior_plan_sha256=WANT, strong_sha256=STRONG, release_sha256=RELEASE,
                 artifact_hashes_verified=148, external_two_scans_passed=True,
                 original_model_commands=case_proof, refusal_controls=refusals,
                 selected_server='R757 already qualified; no R784 promotion',
                 GPU_used=False, future_grant=False,
                 source_sha256=sha(Path(__file__)))
    with (H / 'release-handover-verification.json').open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    return verification, WANT


def main():
    # Reuse the original freezer's unchanged local input checks, fresh remote
    # read-only checks and exclusive plan creation. Do not edit that record.
    path = H / 'freeze.py'
    assert sha(path) == '08391defedd5a6901dd2e56da968362a366b422904c7dfc4b2fcad331c891c9e'
    source = path.read_text()
    edits = {
        "p['predecessor_state']='R785 complete, collected, replayed and independently externally verified; runtime repeats live checks.'":
        "p['predecessor_state']='R785 final reviewer failed a contradictory normal-artifact metadata assertion; all eight model/per-case commands exit0,148 hashes verified and independent two-scan retirement passed. Failure preserved; selected qualified R757 server. Runtime repeats all live checks.'",
        "p['local_validation']={'host-controls.json':sha(H/'host-controls.json')}":
        "p['local_validation']={name:sha(H/name) for name in ('host-controls.json','release-handover-verification.json','freeze-released-predecessor.py')}",
    }
    for old, new in edits.items():
        assert source.count(old) == 1
        source = source.replace(old, new)
    namespace = dict(__name__='retained_freezer', __file__=str(path))
    exec(compile(source, str(path), 'exec'), namespace)
    namespace['readiness'] = readiness
    namespace['main']()


if __name__ == '__main__':
    main()
