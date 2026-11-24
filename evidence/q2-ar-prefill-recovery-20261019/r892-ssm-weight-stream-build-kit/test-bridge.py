# SPDX-License-Identifier: MIT
"""CPU retirement/reuse checks, including an exact historical Mini replay."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r871'
read = lambda p: json.loads(p.read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mini = load('mini_retirement_method', H / 'mini-predecessor.py')
freezer = load('SSM_freeze_method', H / 'freeze-build.py')
sha = mini.sha
historical_plan = read(OLD / 'window-plan.json')
historical_root = OLD / historical_plan['label']
mutations = 0
replay = None
canonical_replay = None
canonical_mutations = 0


def arguments():
    return dict(plan=copy.deepcopy(historical_plan), plan_sha=sha(OLD / 'window-plan.json'),
        strong=read(historical_root / 'strong-closure.json'), strong_sha=sha(historical_root / 'strong-closure.json'),
        release=read(historical_root / 'release.json'), release_sha=sha(historical_root / 'release.json'),
        admission=read(historical_root / 'admission.json'), external=read(historical_root / 'external-check.json'),
        verified=read(OLD / 'collection-verification.json'), review=read(historical_root / 'independent-review.json'),
        expected_label=historical_plan['label'])


class Bridge(unittest.TestCase):
    def refuse(self, values):
        global mutations
        with self.assertRaises((AssertionError, KeyError, IndexError)):
            mini.validate(**values)
        mutations += 1

    def test_actual_complete_canonical_walk_schema_and_failures(self):
        global canonical_replay, canonical_mutations
        canonical = load('actual_completed_canonical', H / 'predecessor.py')
        directory = H.parent / 'r888-q8-normal-delivery-model256k'
        canonical_replay = canonical.bind_collected(directory)
        self.assertEqual(canonical_replay['label'], canonical.LABEL)
        self.assertEqual(canonical_replay['plan_sha256'], canonical.PLAN_SHA)
        root = directory / canonical.LABEL
        rows = dict(plan=read(root / 'plan.json'), plan_sha=canonical.PLAN_SHA,
            strong=read(root / 'strong-closure.json'), strong_sha=sha(root / 'strong-closure.json'),
            release=read(root / 'release.json'), release_sha=sha(root / 'release.json'),
            admission=read(root / 'admission.json'), external=read(directory / 'external-check.json'),
            verified=read(directory / 'verification.json'), driver=read(directory / 'actual-window-driver-result.json'),
            review=read(root / 'independent-review.json'))
        for change in ('incomplete_walks', 'obsolete_profiler_alias', 'missing_frontier', 'boolean_exit'):
            bad = copy.deepcopy(rows)
            if change == 'incomplete_walks':
                bad['verified']['complete_model_walks_collected'] = False
            elif change == 'obsolete_profiler_alias':
                bad['verified'].pop('complete_model_walks_collected')
                bad['verified']['complete_model_profiles_collected'] = True
            elif change == 'missing_frontier':
                bad['review']['actual_original_model_frontiers'] = 767
            else:
                bad['driver']['actual_child_exit_code'] = False
            with self.subTest(change=change), self.assertRaises((AssertionError, KeyError)):
                canonical.validate(**bad)
            canonical_mutations += 1

    def test_requested_R891_plan_is_exact_not_only_a_run_label(self):
        self.assertEqual(mini.LABEL, 'halo-q2-mini-nothink-mtp-20261108-r891')
        current = R / 'evidence' / mini.LABEL
        self.assertEqual(sha(current / 'window-plan.json'), mini.PLAN_SHA256)
        # A fully coherent synthetic receipt chain must still fail if its hash
        # belongs to another plan with the same label. This is not live evidence.
        rows = arguments()
        rows['expected_label'] = mini.LABEL
        rows['plan']['label'] = rows['strong']['label'] = rows['release']['label'] = mini.LABEL
        tail = rows['external']['registry_tail']
        tail['label'] = mini.LABEL
        tail['receipt'] = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + mini.LABEL + '/release.json'
        for value in (mini.PLAN_SHA256, '0' * 64, '1' * 64):
            rows['plan_sha'] = value
            for name in ('strong', 'release', 'admission', 'verified', 'review'):
                rows[name]['plan_sha256'] = value
            if value == mini.PLAN_SHA256:
                self.assertTrue(mini.validate(**rows)['original_operational_passed'])
            else:
                self.refuse(rows)

    def test_historical_original_task_failures_are_preserved_in_complete_replay(self):
        global replay
        replay = mini.inspect_collected(OLD, expected_label=historical_plan['label'], require_driver=False)
        self.assertEqual(replay['original_reward_one'], 13)
        self.assertEqual(replay['original_exceptions'], 1)
        self.assertFalse(replay['original_all_tasks_passed'])
        self.assertFalse(replay['quality_promoted'])
        self.assertFalse(replay['live_process_absence_verified_by_this_CPU_function'])
        with self.assertRaises(AssertionError):
            mini.validate(**{k: v for k, v in arguments().items() if k != 'expected_label'})

    def test_original_scope_counts_and_failed_commands_cannot_be_hidden(self):
        rows = arguments()
        self.assertTrue(mini.validate(**rows)['original_operational_passed'])
        changes = [('plan', 'future_grant', True), ('plan', 'leases', ['foreign']),
            ('plan', 'ports', [8000]), ('plan', 'schema', 'other'), ('plan', 'label', 'other'),
            ('verified', 'passed', False), ('verified', 'inventory_verified', False),
            ('verified', 'external_passed', False), ('verified', 'original_review_passed', False),
            ('verified', 'artifact_hashes_verified', True), ('strong', 'passed', False),
            ('strong', 'independent_review_exit_code', True), ('strong', 'independent_review_exit_code', 1),
            ('release', 'passed', False), ('release', 'future_grant', True),
            ('release', 'strong_closure_sha256', '0' * 64), ('admission', 'masked_preflights_exit', [False, 0]),
            ('admission', 'supervisor_pid', True), ('admission', 'supervisor_start_ticks', 0),
            ('review', 'complete', False), ('review', 'attempted', 18), ('review', 'requested', True),
            ('review', 'reward_one', 19), ('review', 'exceptions', 0), ('review', 'all_tasks_passed', True)]
        for role, key, value in changes:
            bad = copy.deepcopy(rows)
            bad[role][key] = value
            with self.subTest(role=role, key=key):
                self.refuse(bad)
        for value in [1, False]:
            bad = copy.deepcopy(rows)
            bad['strong']['commands'][0]['actual_exit_code'] = value
            self.refuse(bad)
        for flag, value in [('--thinking', 'on'), ('--context', '131072'),
                            ('--kv-cache-ram-mb', '4096'), ('--kv-live-session-cache', 'off')]:
            bad = copy.deepcopy(rows)
            argv = bad['plan']['server_arguments']
            argv[argv.index(flag) + 1] = value
            self.refuse(bad)

    def test_two_complete_owned_process_and_container_scans_are_required(self):
        rows = arguments()
        for role in ('strong', 'external'):
            for index in range(2):
                for key, value in [('kfd', [999]), ('groups', {}), ('owned_pids', [999])]:
                    bad = copy.deepcopy(rows)
                    bad[role]['scans'][index][key] = value
                    self.refuse(bad)
            bad = copy.deepcopy(rows)
            bad[role]['scans'].pop()
            self.refuse(bad)
        for role, key in [('strong', 'container_closure'), ('external', None)]:
            bad = copy.deepcopy(rows)
            target = bad[role][key] if key else bad[role]
            target['owned_containers_remaining'] = ['one-owned-container']
            self.refuse(bad)
        for key, value in [('event', 'window_admit'), ('label', 'old-owner'), ('boot_id', 'other-boot'),
                           ('receipt_sha256', '0' * 64), ('strong_closure_sha256', '0' * 64),
                           ('future_grant', True), ('owner', 'foreign')]:
            bad = copy.deepcopy(rows)
            bad['external']['registry_tail'][key] = value
            self.refuse(bad)

    def test_partial_Mini_does_not_open_or_hash_model_payloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            for name in (None, 'collection-verification.json', 'automatic-result.json'):
                if name:
                    (Path(temporary) / name).write_text('{}')
                with patch.object(mini, 'sha') as digest, self.assertRaises(mini.NotReady):
                    mini.bind_collected(temporary)
                digest.assert_not_called()

    def test_actual_freezer_path_waits_before_any_SSH(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(freezer, 'PRIOR', Path(temporary)), \
                    patch.object(freezer.subprocess, 'run') as remote, \
                    patch('sys.stdout', new_callable=io.StringIO) as output:
                self.assertEqual(freezer.main(), 75)
            remote.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())['state'], 'WAITING_FOR_REQUESTED_MINI_RETIREMENT')
        self.assertFalse((H / 'masked-build-plan.json').exists())

    def test_current_normal_artifact_and_numerical_capsule_have_separate_authority(self):
        binding = read(H / 'normal-build-binding.json')
        preparation = read(H / 'preparation.json')
        self.assertEqual(binding['label'], 'lie-q8-weight-hint-normal-build-20261108-r886')
        self.assertEqual(preparation['normal_build_hashes_reverified'], 7662)
        p = read(H / 'validation-fixture.json')
        self.assertEqual(len(p['installed_files']), 31)
        self.assertTrue(all(r['path'].startswith(('/usr/', '/opt/')) for r in p['installed_files']))
        capsule = H.parent / 'r881-ssm-weight-stream-source-capsule/package'
        self.assertEqual(sha(capsule / 'workspace.tar.gz'), preparation['source_capsule_sha256'])
        self.assertEqual(sha(capsule / 'workspace-inputs.json'), preparation['source_manifest_sha256'])
        manifest = read(capsule / 'workspace-inputs.json')
        for name in ('inputs/native.a', 'inputs/matrix.a', 'inputs/native.o', 'inputs/native.hsaco'):
            self.assertGreater(manifest[name]['bytes'], 0)
            self.assertEqual(len(manifest[name]['sha256']), 64)
        for name in ('workspace.tar.gz', 'workspace-inputs.json'):
            self.assertEqual(R / p['local_inputs'][name], capsule / name)
        self.assertFalse((H / 'workspace.tar.gz').exists())

    def test_actual_lifecycle_and_reviewer_function_bodies_are_preserved(self):
        def functions(path):
            return {n.name: ast.dump(n) for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.FunctionDef)}
        old = H.parent / 'r883-ssm-weight-stream-build-kit'
        for name in ('build-controller.py', 'owned-build-helpers.py', 'build-case.py', 'launch-build.py',
                     'drive-build.py', 'collect-build.py', 'external-build-check.py', 'safe-extraction.py'):
            self.assertEqual(functions(H / name), functions(old / name), name)
        self.assertEqual(len(functions(H / 'owned-build-helpers.py')), 18)
        self.assertEqual(functions(H / 'build-review.py'), functions(R / 'tools/qualification/ssm-weight-stream-review.py'))


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Bridge))
    if result.wasSuccessful():
        record = dict(passed=True, CPU_only=True, actual_GPU_build=False, target_access=False,
            tests_run=result.testsRun, refused_mutations=mutations,
            historical_Mini_replayed_label=replay['label'], historical_reward_one=13, historical_exceptions=1,
            current_R891_qualified=False, live_retirement_inferred=False,
            pending_requested_Mini_blocks_SSM_before_SSH=True,
            canonical_actual_replay=canonical_replay['label'], canonical_refused_mutations=canonical_mutations,
            requested_Mini_plan_sha256=mini.PLAN_SHA256,
            source_sha256={n: sha(H / n) for n in ('test-bridge.py', 'mini-predecessor.py', 'predecessor.py',
                'freeze-build.py', 'artifact.py', 'validation-fixture.json', 'normal-build-binding.json')}, future_grant=False)
        (H / 'bridge-checks.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record))
    raise SystemExit(0 if result.wasSuccessful() else 1)
