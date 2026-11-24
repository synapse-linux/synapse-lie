# SPDX-License-Identifier: MIT
"""CPU-only build-driver checks; no CMake, compiler, HIP or GPU execution."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('build_driver', Path(__file__).with_name('q8-generic-cu-build.py'))
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class Driver(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='q8-build-CPU-')
        self.root = Path(self.temp.name)
        self.out = self.root / 'logs'
        self.out.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_log_preserves_success_failure_and_refuses_duplicate_command(self):
        log = driver.CommandLog(self.root, self.out)
        result = log.run('success', [sys.executable, '-B', '-c', 'print("owned CPU child")'])
        self.assertEqual(result.read_text(), 'owned CPU child\n')
        with self.assertRaises(ValueError):
            log.run('failure', [sys.executable, '-B', '-c', 'raise SystemExit(7)'])
        self.assertEqual([r['actual_exit_code'] for r in log.commands], [0, 7])
        self.assertEqual(json.loads((self.out / 'commands.json').read_text()), log.commands)
        with self.assertRaises(ValueError):
            log.run('success', [sys.executable, '-B', '-c', 'raise SystemExit(99)'])
        self.assertEqual(len(log.commands), 2)

    def test_log_preserves_spawn_and_timeout_without_fabricated_exit(self):
        log = driver.CommandLog(self.root, self.out)
        with self.assertRaises(ValueError):
            log.run('missing', [str(self.root / 'does-not-exist')])
        with self.assertRaises(ValueError):
            log.run('timeout', [sys.executable, '-B', '-c', 'import time;time.sleep(5)'], timeout=.05)
        self.assertEqual([r['actual_exit_code'] for r in log.commands], [None, None])
        self.assertIn('FileNotFoundError', log.commands[0]['error'])
        self.assertIn('TimeoutExpired', log.commands[1]['error'])

    def test_relative_paths_refuse_escape_symlink_and_unsafe_names(self):
        path = self.root / 'regular'; path.write_text('owned')
        self.assertEqual(driver.local_file(self.root, 'regular'), path)
        (self.root / 'link').symlink_to(path)
        for name in ['', '../foreign', '/absolute', 'one/../two', '.git/config',
                     'line\nbreak', 'a\0b', './regular', 'link']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                driver.local_file(self.root, name)

    def test_actual_query_input_guard_required_not_order_only(self):
        build = self.root / 'build'
        guard = build / 'generic-cu-compile-contract.json'
        query = ('CMakeFiles/private.dir/probe.o:\n  input: HIP_COMPILER\n'
                 '    /owned/probe.hip\n    | generic-cu-compile-contract.json\n'
                 '    || order-only\n  outputs:\n    q8_generic_cu\n')
        driver.query_has_guard(query, guard, build)
        driver.query_has_guard(query.replace('generic-cu-compile-contract.json', str(guard)), guard, build)
        for wrong in [query.replace('    | generic', '    || generic'),
                      query.replace('generic-cu-compile-contract.json', 'other.json'),
                      query.replace('    | generic-cu-compile-contract.json\n', '')
                          .replace('  outputs:', '  validations:\n    generic-cu-compile-contract.json\n  outputs:'),
                      query.replace('  outputs:', '  unrelated:'),
                      query.replace('    || order-only', '    | generic-cu-compile-contract.json')]:
            with self.subTest(query=wrong), self.assertRaises(ValueError):
                driver.query_has_guard(wrong, guard, build)

    def test_ctest_fixtures_reject_failure_skip_duplicate_and_missing(self):
        path = self.root / 'fixture.xml'
        good = '<testsuite><testcase name="first"/><testcase name="second"/></testsuite>'
        path.write_text(good)
        self.assertEqual(driver.verify_ctest(path, ['first', 'second']), 2)
        for wrong in [good.replace('name="second"', 'name="first"'),
                      good.replace('<testcase name="second"/>', ''),
                      good.replace('<testcase name="first"/>', '<testcase name="first"><skipped/></testcase>'),
                      good.replace('<testcase name="first"/>', '<testcase name="first"><failure/></testcase>'),
                      good.replace('<testcase name="first"/>', '<testcase name="first"><error/></testcase>')]:
            path.write_text(wrong)
            with self.subTest(xml=wrong), self.assertRaises(ValueError):
                driver.verify_ctest(path, ['first', 'second'])


def actual_capsule(root):
    """Validate the actual prepared capsule and refuse changed manifest/data."""
    contract, rows = driver.verify_inputs(root)
    refused = 0
    with tempfile.TemporaryDirectory(prefix='q8-capsule-CPU-') as temp:
        copy_root = Path(temp)
        # Small owned temporary copies work across workspace/tmp filesystems;
        # no mutant writes the retained source or original numerical object.
        import shutil
        for name in [*rows, 'build-contract.json', 'source-inputs.json']:
            target = copy_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        def reject(change):
            nonlocal refused
            mutated = copy.deepcopy(contract)
            change(mutated)
            target = copy_root / 'build-contract.json'
            target.unlink()
            target.write_text(json.dumps(mutated))
            try:
                driver.verify_inputs(copy_root)
            except (ValueError, OSError):
                refused += 1
            else:
                raise AssertionError('Changed capsule contract was accepted')
        for key, value in [('future_grant', True), ('model_inference', True), ('GPU_masked', False),
                           ('target', 'gfx1100'), ('source_manifest_sha256', '0' * 64),
                           ('native_object', 'missing.o'), ('native_image', 'missing.hsaco'),
                           ('native_custody', 'missing.json')]:
            reject(lambda row, k=key, v=value: row.__setitem__(k, v))
        target = copy_root / 'build-contract.json'
        target.unlink(); target.write_bytes((root / 'build-contract.json').read_bytes())
        name = next(k for k in rows if k.endswith('q8-generic-cu-build.py'))
        changed = copy_root / name
        changed.unlink(); changed.write_bytes(b'changed source\n')
        try:
            driver.verify_inputs(copy_root)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Changed actual source accepted')
    driver.verify_inputs(root)
    return dict(actual_prepared_input_files=len(rows), changed_capsule_refusals=refused,
                compiler_invoked=False, GPU_used=False)


if __name__ == '__main__':
    capsule = actual_capsule(Path(sys.argv[1]).resolve()) if len(sys.argv) == 2 else None
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Driver)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(json.dumps(dict(passed=True, CPU_test_methods=result.testsRun, actual_capsule=capsule,
                              actual_CMake_or_CTest_execution=False, GPU_used=False)))
    raise SystemExit(0 if result.wasSuccessful() else 1)
