# SPDX-License-Identifier: MIT
"""Early-wait and source binding controls; no SSH, stage or ownership."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

H = Path(__file__).resolve().parent
R = H.parents[2]
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value
subject = load('unfrozen_ssm_build', H / 'freeze-build.py')
prior = load('normal_Q8_retirement_controls', H / 'predecessor.py')


class FreezeWait(unittest.TestCase):
    def test_synthetic_ready_path_writes_one_plan_and_never_admits_or_launches(self):
        # A complete CPU-only orchestration fixture, not real remote evidence.
        # Its generated plan and fake preflight remain in a deleted temp tree.
        with tempfile.TemporaryDirectory() as temporary:
            scope = Path(temporary)
            for source in H.iterdir():
                if source.is_file(): shutil.copyfile(source, scope / source.name)
            checks = json.loads((scope / 'freeze-wait-checks.json').read_bytes())
            checks['source_sha256']['test-freeze.py'] = subject.sha(scope / 'test-freeze.py')
            (scope / 'freeze-wait-checks.json').write_text(json.dumps(checks))
            p = json.loads((scope / 'validation-fixture.json').read_bytes())
            fixtures = load('synthetic_build_retirement', H / 'test-predecessor.py')
            rows = fixtures.fixture()
            rows['plan']['boot_id'] = p['boot_id']
            rows['external']['registry_tail']['boot_id'] = p['boot_id']
            previous = fixtures.subject.validate(**rows)
            previous['local_terminal_receipt_sha256'] = {'plan.json': '1' * 64}
            saved_load = subject.module
            def modules(name, path):
                return prior if name == 'normal_Q8_retirement' else saved_load(name, path)
            reply = SimpleNamespace(returncode=0, stderr=b'', stdout=json.dumps(dict(
                passed=True, registry_tail=previous['registry_tail'], previous_registry_sha256='4' * 64,
                remote_stage=False, admitted=False, GPU_used=False, future_grant=False)).encode())
            output = io.StringIO()
            with patch.object(subject, 'H', scope), patch.object(subject, 'module', side_effect=modules), \
                 patch.object(prior, 'bind_collected', return_value=previous), \
                 patch.object(subject.subprocess, 'run', return_value=reply) as remote, \
                 patch.object(subject.subprocess, 'check_output', return_value='CPU-method-not-a-build\n'), \
                 contextlib.redirect_stdout(output):
                self.assertEqual(subject.main(), 0)
                remote.assert_called_once()
                self.assertEqual(remote.call_args.args[0][0], 'ssh')
                self.assertIn(b'group_members', remote.call_args.kwargs['input'])
                frozen = json.loads((scope / 'masked-build-plan.json').read_bytes())
                self.assertNotIn('test_fixture_only_not_admission', frozen)
                self.assertEqual(frozen['predecessor']['label'], prior.LABEL)
                self.assertIs(frozen['GPU_masked'], True)
                self.assertIs(frozen['future_grant'], False)
                self.assertFalse((scope / 'actual-masked-build-driver-result.json').exists())
                with self.assertRaises(AssertionError): subject.main()
                remote.assert_called_once()
            row = json.loads(output.getvalue())
            self.assertIs(row['admitted'], False)
            self.assertIs(row['remote_stage'], False)
            self.assertIs(row['new_GPU_work'], False)

    def test_actual_incomplete_predecessor_returns_wait_before_target_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = io.StringIO()
            with patch.object(subject, 'PRIOR', Path(temporary)), patch.object(subject, 'module', return_value=prior), \
                 patch.object(subject.subprocess, 'run') as remote, contextlib.redirect_stdout(output):
                self.assertEqual(subject.main(), 75)
            remote.assert_not_called()
            row = json.loads(output.getvalue())
            self.assertEqual(row['state'], 'WAITING_FOR_ORIGINAL_NORMAL_Q8_COLLECTION')
            for key in ('admitted', 'remote_action', 'new_GPU_work', 'future_grant'):
                self.assertIs(row[key], False)
        self.assertFalse((H / 'masked-build-plan.json').exists())

    def test_generated_review_and_lifecycle_functions_match_authoritative_sources(self):
        def bodies(text):
            return {n.name: ast.dump(n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(bodies((H / 'build-review.py').read_text()),
                         bodies((R / 'tools/qualification/ssm-weight-stream-review.py').read_text()))
        old = H.parent / 'r874-q8-weight-hint-normal-build'
        self.assertEqual((H / 'owned-build-helpers.py').read_bytes(), (old / 'owned-build-helpers.py').read_bytes())
        self.assertEqual(len(bodies((H / 'owned-build-helpers.py').read_text())), 18)
        for name in ('launch-build.py', 'drive-build.py', 'collect-build.py', 'safe-extraction.py', 'test-build-method.py'):
            self.assertEqual((H / name).read_bytes(), (old / name).read_bytes(), name)
        prepared = json.loads((H / 'preparation.json').read_bytes())
        for name, pin in prepared['source_sha256'].items():
            self.assertEqual(hashlib.sha256((H / name).read_bytes()).hexdigest(), pin, name)
        self.assertEqual(prepared['SDK_file_pins'], 141)
        self.assertFalse(prepared['scope_frozen'])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(FreezeWait))
    if result.wasSuccessful():
        (H / 'freeze-wait-checks.json').write_text(json.dumps(dict(passed=True, actual_CPU_unittest_cases=result.testsRun,
            positive_freeze_is_synthetic_CPU_fixture_only=True,
            no_target_access_on_incomplete_predecessor=True, GPU_used=False, future_grant=False,
            source_sha256={n: subject.sha(H / n) for n in ('freeze-build.py', 'predecessor.py', 'test-freeze.py')}), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
