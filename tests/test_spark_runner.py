# SPDX-License-Identifier: MIT
"""CPU-only supervisor failure fixtures. Hardware observers are mocked."""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('spark_run', Path(__file__).resolve().parents[1] / 'tools/spark-run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lie-runner-fixture-')
        self.root = Path(self.temp.name)
        self.output = self.root / 'evidence'
        self.old_signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def tearDown(self):
        for s, handler in self.old_signals.items():
            signal.signal(s, handler)
        self.temp.cleanup()

    def execute(self, code='pass', observations=None, host=True, lease_fd=None, thermal_profile='conservative',
                acpi_thermal_factory=None):
        argv = ['spark-run', '--root', str(self.root), '--output', str(self.output),
                '--memory-budget-mib', '1', '--thermal-profile', thermal_profile,
                '--timeout', '10', '--', sys.executable, '-c', code]
        normal = {'violations': [], 'available_bytes': 32 * 1024**2}
        uname = os.uname_result(('Linux', 'fixture', '1', '1', 'aarch64' if host else 'x86_64'))
        with patch.object(sys, 'argv', argv), patch.object(runner.os, 'uname', return_value=uname), \
                patch.dict(os.environ, SSH_CONNECTION='127.0.0.1 1234 192.168.5.158 22'), \
                patch.object(runner, 'sensors', return_value=[]), \
                patch.object(runner, 'reference_processes', return_value={}), \
                patch.object(runner, 'observe', side_effect=observations, return_value=normal), \
                contextlib.redirect_stdout(io.StringIO()):
            result = runner.main(lease_fd=lease_fd, acpi_thermal_factory=acpi_thermal_factory)
        receipt = json.loads((self.output / 'result.json').read_text())
        self.assertEqual(result, receipt['exit_code'])
        return receipt

    def test_exit_code_and_release(self):
        r = self.execute('raise SystemExit(7)')
        self.assertEqual(r['child_exit_code'], 7)
        self.assertEqual(r['exit_code'], 7)
        self.assertTrue(r['child_absent'])
        with (self.root / 'coordination/gpu.lock').open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        events = [json.loads(s)['event'] for s in (self.root / 'coordination/runs.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['start', 'end'])

    def test_selected_fan_profile_is_installed_and_recorded(self):
        profile = 'fan-controller-firmware-margin-v1'
        with patch.object(runner, 'install_thermal_profile') as install:
            r = self.execute(thermal_profile=profile)
        install.assert_called_once_with(profile, None)
        self.assertEqual(r['thermal_profile'], profile)

    def test_selected_acpi_profile_loads_frozen_factory(self):
        monitor = object()
        calls = []

        def make_thermal(query, gpu, limit):
            calls.append((query, gpu, limit))
            return monitor

        with patch.object(runner, 'THERMAL_MONITOR', None):
            r = self.execute(thermal_profile=runner.ACPI_100_PROFILE, acpi_thermal_factory=make_thermal)
            self.assertIs(runner.THERMAL_MONITOR, monitor)
        self.assertEqual(calls, [(runner.query, runner.GPU, 100)])
        self.assertEqual(r['thermal_profile'], runner.ACPI_100_PROFILE)

    def test_full_speed_thermal_sample_controls_poll_interval(self):
        normal = {'violations': [], 'available_bytes': 32 * 1024**2, 'telemetry_interval_s': .5}
        intervals = []
        with patch.object(runner.time, 'sleep', side_effect=intervals.append):
            self.execute('import time; time.sleep(.05)', observations=lambda *_: normal)
        self.assertIn(.5, intervals)

    def test_wrong_host_never_spawns(self):
        r = self.execute(host=False)
        self.assertEqual(r['exit_code'], 125)
        self.assertIsNone(r['child_exit_code'])

    def test_busy_lease_never_spawns(self):
        (self.root / 'coordination').mkdir()
        with (self.root / 'coordination/gpu.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIsNone(self.execute()['child_exit_code'])

    def test_symlink_never_spawns(self):
        (self.root / 'coordination').mkdir()
        target = self.root / 'foreign'
        target.write_text('untouched')
        (self.root / 'coordination/gpu.lock').symlink_to(target)
        self.assertIsNone(self.execute()['child_exit_code'])
        self.assertEqual(target.read_text(), 'untouched')

    def test_failure_observation_retained(self):
        bad = {'violations': ['GPU thermal limit'], 'gpu_c': 86}
        r = self.execute(observations=[bad])
        self.assertIsNone(r['child_exit_code'])
        self.assertEqual(json.loads((self.output / 'observations.jsonl').read_text())['gpu_c'], 86)

    def test_memory_refusal(self):
        r = self.execute(observations=[{'violations': [], 'available_bytes': 0}])
        self.assertIsNone(r['child_exit_code'])
        self.assertIn('memory budget', r['reason'])

    def test_own_child_stopped_on_observer_failure(self):
        normal = {'violations': [], 'available_bytes': 32 * 1024**2}
        r = self.execute('import time; time.sleep(30)', [normal, RuntimeError('sensor failed'), normal])
        self.assertEqual(r['exit_code'], 125)
        self.assertEqual(r['child_exit_code'], -signal.SIGTERM)
        self.assertTrue(r['child_absent'])
        self.assertFalse(r['remaining_owned_identities'])

    def test_lease_replacement_detected(self):
        lock = self.root / 'lock'
        with lock.open('w') as opened:
            runner.check_lease(opened.fileno(), lock)
            lock.rename(self.root / 'old')
            lock.touch()
            with self.assertRaises(RuntimeError):
                runner.check_lease(opened.fileno(), lock)

    def test_borrowed_lease_remains_with_enclosing_owner(self):
        (self.root / 'coordination').mkdir()
        path = self.root / 'coordination/gpu.lock'
        with path.open('w') as parent:
            fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.execute(lease_fd=parent.fileno())
            self.assertEqual(result['exit_code'], 0)
            self.assertTrue(result['child_absent'])
            self.assertEqual(os.fstat(parent.fileno()).st_ino, path.stat().st_ino)
            with path.open() as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with path.open() as released:
            fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def process_tree_case(self, orphan):
        ready = self.root / 'ready'
        source = ('import pathlib,subprocess,sys,time;'
                  'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"],start_new_session=True);'
                  'pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(30)')
        parent = subprocess.Popen([sys.executable, '-c', source, str(ready)], start_new_session=True)
        foreign = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'], start_new_session=True)
        tree = runner.OwnedTree(runner.identity(parent.pid))
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(ready.exists())
            descendant = runner.identity(int(ready.read_text()))
            self.assertNotEqual(descendant['group'], parent.pid)
            self.assertTrue(tree.owns(descendant))
            self.assertFalse(tree.owns(runner.identity(foreign.pid)))
            self.assertFalse(tree.owns(dict(descendant, start_ticks=descendant['start_ticks'] + 1)))
            if orphan:
                parent.terminate()
                deadline = time.monotonic() + 5
                while not runner.exited(parent) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(runner.exited(parent))
                self.assertTrue(tree.owns(runner.identity(descendant['pid'])))
            remaining = tree.stop(parent)
            self.assertFalse(tree.live())
            self.assertTrue(all(p['state'] == 'Z' for p in remaining))
            self.assertIsNone(foreign.poll())
        finally:
            if tree.live():
                tree.stop(parent)
            tree.close()
            foreign.terminate()
            foreign.wait(timeout=5)

    def test_profiler_process_tree_crosses_session_without_adopting_foreign(self):
        self.process_tree_case(False)

    def test_known_profiler_orphan_remains_owned_by_pidfd(self):
        self.process_tree_case(True)


if __name__ == '__main__':
    unittest.main()
