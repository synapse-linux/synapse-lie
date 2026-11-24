# SPDX-License-Identifier: MIT
"""Synthetic CPU retirement controls; no original build/device proof."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('SSM_build_predecessor', H / 'predecessor.py')
subject = importlib.util.module_from_spec(spec);spec.loader.exec_module(subject)


def fixture():
    plan_sha, strong_sha, release_sha = '1' * 64, '2' * 64, '3' * 64
    label = subject.LABEL
    plan = dict(label=label, schema='synapse-lie.q8-weight-hint-normal-build.v1', GPU_masked=True,
        boot_id='CPU-method-boot', lease_policy='owner-waived-five-fds', leases=[], ports=[],
        model_inference=False, model_payload_access=False, remote_installation=False,
        normal_artifact_promoted=False, future_grant=False)
    scans = [dict(kfd=[], groups={'201': [], '202': []}) for _ in range(2)]
    strong = dict(label=label, passed=True, plan_sha256=plan_sha, GPU_masked=True,
        model_inference=False, future_grant=False, artifact_hashes={'one-owned-record.json': '4' * 64},
        commands=[dict(role=role, actual_exit_code=0) for role in ('build', 'review')],
        owned_identities=[dict(pid=p, start_ticks=p + 100, process_group=p) for p in (201, 202)], scans=scans)
    release = dict(passed=True, plan_sha256=plan_sha, strong_closure_sha256=strong_sha,
                   future_grant=False, lease_policy=plan['lease_policy'])
    admission = dict(plan_sha256=plan_sha, GPU_masked=True, model_inference=False,
        lease_policy=plan['lease_policy'], supervisor_pid=200, supervisor_start_ticks=300)
    tail = dict(label=label, event='window_release', boot_id=plan['boot_id'], owner='synapse-lie-root',
        future_grant=False, receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + label + '/release.json',
        receipt_sha256=release_sha, strong_closure_sha256=strong_sha)
    external = dict(passed=True, boot_matches=True, receipts_match=True, model_metadata_unchanged=True,
        ports_free={}, release_sha256=release_sha, scans=[dict(s, owned_pids=[]) for s in copy.deepcopy(scans)], registry_tail=tail)
    verified = dict(passed=True, full_build_outputs_collected=True, external_passed=True,
        actual_GPU_qualification=False, strong_sha256=strong_sha, release_sha256=release_sha, artifact_hashes_verified=1)
    driver = dict(actual_child_exit_code=0, timeout=False, error=None)
    review = dict(passed=True, plan_sha256=plan_sha, actual_CTests=38, actual_normal_clients_linked=True,
        all38_original_device_images_exact=True, model_inference=False, GPU_used=False,
        actual_GPU_launch_verified=False, normal_artifact_promoted=False, future_grant=False)
    return dict(plan=plan, plan_sha=plan_sha, strong=strong, strong_sha=strong_sha,
        release=release, release_sha=release_sha, admission=admission, external=external,
        verified=verified, driver=driver, review=review)


class Retirement(unittest.TestCase):
    def test_typed_success_and_expected_scope_cannot_be_inferred_from_a_marker(self):
        good = fixture();result = subject.validate(**good)
        self.assertFalse(result['live_process_absence_verified_by_this_CPU_function'])
        changes = [
            ('plan', 'label', 'old-run'), ('plan', 'schema', 'other'), ('plan', 'future_grant', True),
            ('plan', 'GPU_masked', False), ('plan', 'leases', ['lease']), ('plan', 'ports', [8000]),
            ('plan', 'test_fixture_only_not_admission', True), ('plan', 'model_inference', True),
            ('plan', 'model_payload_access', True), ('plan', 'normal_artifact_promoted', True),
            ('verified', 'passed', False), ('verified', 'full_build_outputs_collected', False),
            ('verified', 'external_passed', False), ('verified', 'actual_GPU_qualification', True),
            ('verified', 'strong_sha256', '0' * 64), ('verified', 'release_sha256', '0' * 64),
            ('verified', 'artifact_hashes_verified', True), ('verified', 'artifact_hashes_verified', 2),
            ('strong', 'passed', False), ('strong', 'GPU_masked', False), ('strong', 'future_grant', True),
            ('strong', 'commands', []), ('release', 'passed', False), ('release', 'future_grant', True),
            ('release', 'plan_sha256', '0' * 64), ('release', 'strong_closure_sha256', '0' * 64),
            ('driver', 'actual_child_exit_code', True), ('driver', 'actual_child_exit_code', 17),
            ('driver', 'timeout', True), ('driver', 'error', 'original failure'),
            ('admission', 'supervisor_pid', True), ('admission', 'supervisor_start_ticks', 0),
            ('admission', 'GPU_masked', False), ('admission', 'lease_policy', 'other'),
            ('external', 'passed', False), ('external', 'model_metadata_unchanged', False),
            ('external', 'boot_matches', False), ('external', 'receipts_match', False),
            ('external', 'ports_free', {'8000': True}), ('review', 'passed', False),
            ('review', 'actual_GPU_launch_verified', True), ('review', 'actual_CTests', True),
            ('review', 'actual_CTests', 37), ('review', 'all38_original_device_images_exact', False),
            ('review', 'actual_normal_clients_linked', False), ('review', 'GPU_used', True)]
        for role, key, value in changes:
            bad = copy.deepcopy(good);bad[role][key] = value
            with self.subTest(role=role, key=key), self.assertRaises(AssertionError): subject.validate(**bad)
        for role in ('build', 'review'):
            bad = copy.deepcopy(good)
            next(r for r in bad['strong']['commands'] if r['role'] == role)['actual_exit_code'] = False
            with self.subTest(command=role), self.assertRaises(AssertionError): subject.validate(**bad)

    def test_two_complete_owned_scans_and_retired_groups_are_required(self):
        good = fixture()
        for owner in ('strong', 'external'):
            for index in range(2):
                for key, value in [('kfd', [201]), ('groups', {'201': []}),
                                   ('groups', {'201': [201], '202': []}), ('owned_pids', [201])]:
                    bad = copy.deepcopy(good);bad[owner]['scans'][index][key] = value
                    with self.subTest(owner=owner, index=index, key=key), self.assertRaises(AssertionError):
                        subject.validate(**bad)
            bad = copy.deepcopy(good);bad[owner]['scans'].pop()
            with self.assertRaises(AssertionError): subject.validate(**bad)
        for field in ('pid', 'start_ticks', 'process_group'):
            bad = copy.deepcopy(good);bad['strong']['owned_identities'][0][field] = True
            with self.assertRaises(AssertionError): subject.validate(**bad)

    def test_registry_link_and_owner_must_match_original_receipts(self):
        good = fixture()
        for key, value in [('label', 'other'), ('event', 'window_admit'), ('boot_id', 'other'),
                           ('owner', 'other'), ('future_grant', True), ('receipt', '/tmp/other'),
                           ('receipt_sha256', '0' * 64), ('strong_closure_sha256', '0' * 64)]:
            bad = copy.deepcopy(good);bad['external']['registry_tail'][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError): subject.validate(**bad)

    def test_incomplete_collection_does_not_read_or_hash_a_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(subject, 'sha') as digest, self.assertRaises(subject.NotReady):
                subject.bind_collected(temporary)
            digest.assert_not_called()
            (Path(temporary) / 'verification.json').write_text('{}')
            with patch.object(subject, 'sha') as digest, self.assertRaises(subject.NotReady):
                subject.bind_collected(temporary)
            digest.assert_not_called()

    def test_complete_CPU_receipt_fixture_checks_actual_file_custody(self):
        # These invented receipts live only in an owned temp tree. The test
        # verifies hash/extent binding, never original target retirement.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary);root = directory / subject.LABEL;root.mkdir()
            rows = fixture()
            def save(path, value): path.write_text(json.dumps(value, sort_keys=True))
            save(root / 'plan.json', rows['plan'])
            plan_sha = subject.sha(root / 'plan.json')
            for role in ('strong', 'release', 'admission', 'review'): rows[role]['plan_sha256'] = plan_sha
            save(directory / 'masked-build-plan.json', rows['plan'])
            (directory / 'masked-build-plan.sha256').write_text(plan_sha + '\n')
            save(root / 'admission.json', rows['admission'])
            save(root / 'independent-review.json', rows['review'])
            (root / 'owned-code-fixture.c').write_bytes(b'CPU custody fixture; not compiled')
            rows['strong']['artifact_hashes'] = {p.name: subject.sha(p) for p in root.iterdir()}
            save(root / 'strong-closure.json', rows['strong'])
            strong_sha = subject.sha(root / 'strong-closure.json')
            rows['release']['strong_closure_sha256'] = strong_sha
            save(root / 'release.json', rows['release'])
            release_sha = subject.sha(root / 'release.json')
            rows['external']['release_sha256'] = release_sha
            rows['external']['registry_tail'].update(receipt_sha256=release_sha, strong_closure_sha256=strong_sha)
            rows['verified'].update(strong_sha256=strong_sha, release_sha256=release_sha,
                artifact_hashes_verified=len(rows['strong']['artifact_hashes']))
            save(directory / 'external-check.json', rows['external'])
            save(directory / 'external-check-exit.json', {'actual_exit_code': 0})
            save(directory / 'verification.json', rows['verified'])
            save(directory / 'actual-masked-build-driver-result.json', rows['driver'])
            result = subject.bind_collected(directory)
            self.assertEqual(result['plan_sha256'], plan_sha)
            self.assertEqual(result['release_sha256'], release_sha)
            self.assertFalse(result['live_process_absence_verified_by_this_CPU_function'])
            (root / 'owned-code-fixture.c').write_bytes(b'changed CPU source, marker still green')
            with self.assertRaises(AssertionError): subject.bind_collected(directory)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Retirement)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        (H / 'predecessor-checks.json').write_text(json.dumps(dict(passed=True, actual_CPU_unittest_cases=result.testsRun,
            synthetic_receipt_controls_only=True, GPU_used=False, future_grant=False,
            source_sha256={n: subject.sha(H / n) for n in ('predecessor.py', 'test-predecessor.py')}), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
