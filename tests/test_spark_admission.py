#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only policy fixtures; mocked GPU observations never run a GPU command."""
import contextlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('spark_run', Path(__file__).resolve().parents[1] / 'tools/spark-run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Admission(unittest.TestCase):
    def query(self, argv):
        if '--query-gpu=uuid,temperature.gpu,utilization.gpu' in argv:
            return f'{runner.GPU}, 40, 0\n'
        self.assertIn('--query-compute-apps=pid,used_gpu_memory', argv)
        return '2423815, 105353\n'

    def identity(self, pid):
        return dict(pid=pid, start_ticks=49904449, group=2423815, state='S')

    def test_explicit_full_model_budget(self):
        self.assertTrue(runner.valid_limits(8192, 600))
        self.assertFalse(runner.valid_limits(8193, 600))
        self.assertTrue(runner.valid_limits(81920, 1800, True))
        self.assertTrue(runner.valid_limits(131072, 7200, True))
        for budget, timeout in [(0, 600), (131073, 600), (81920, 0), (81920, 7201)]:
            self.assertFalse(runner.valid_limits(budget, timeout, True))

    def test_reference_requires_coexistence_mode(self):
        with patch.object(runner, 'query', self.query), patch.object(runner, 'identity', self.identity):
            ordinary = runner.observe([])
            exclusive = runner.observe([], exclusive_model=True)
            self.assertEqual(ordinary['violations'], [])
            self.assertEqual(exclusive['violations'], ['Reference process present in exclusive model window'])
            self.assertEqual(ordinary['clients'], exclusive['clients'])
            log = io.StringIO()
            with self.assertRaisesRegex(RuntimeError, 'Reference process present'):
                runner.sample(log, [], exclusive_model=True)
            self.assertTrue(json.loads(log.getvalue())['clients'][0]['reference'])

    def test_owned_and_unknown_clients(self):
        with patch.object(runner, 'query', self.query):
            with patch.object(runner, 'identity', return_value=dict(pid=2423815, start_ticks=99, group=10, state='R')):
                self.assertEqual(runner.observe([], owned_group=10, exclusive_model=True)['violations'], [])
                self.assertEqual(runner.observe([], owned_group=11, exclusive_model=True)['violations'], ['Unadmitted GPU process observed'])
            with patch.object(runner, 'identity', return_value=None):
                self.assertTrue(runner.observe([], exclusive_model=True)['clients'][0]['exited_during_observation'])

    def test_reference_refusal_precedes_child(self):
        with tempfile.TemporaryDirectory(prefix='spark-admission-', dir='.') as directory:
            root = Path(directory).resolve()
            argv = ['spark-run.py', '--root', str(root), '--output', str(root / 'result'),
                    '--memory-budget-mib', '81920', '--exclusive-model', '--', 'never-run']
            with (patch.object(sys, 'argv', argv),
                  patch.object(runner, 'query', self.query),
                  patch.object(runner, 'identity', self.identity),
                  patch.object(runner, 'sensors', return_value=[]),
                  patch.object(runner.os, 'uname', return_value=SimpleNamespace(machine='aarch64')),
                  patch.dict(os.environ, SSH_CONNECTION='192.168.5.155 1 192.168.5.158 22'),
                  patch.object(runner.signal, 'signal'),
                  patch.object(runner.subprocess, 'Popen') as launch,
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(runner.main(), 125)
                launch.assert_not_called()
            result = json.loads((root / 'result/result.json').read_text())
            self.assertTrue(result['exclusive_model'])
            self.assertIsNone(result['child_exit_code'])
            self.assertNotIn('child', result)
            self.assertIn('Reference process present', result['reason'])


if __name__ == '__main__':
    unittest.main()
