# SPDX-License-Identifier: MIT
"""CPU build-method controls. Synthetic commands are never build evidence."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('private_ssm_builder', Q / 'ssm-weight-stream-build.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def fixture(root, *, client=False):
    directory = root / ('build/client' if client else 'build/private')
    directory.mkdir(parents=True)
    rows = []
    if client:
        for name in ['ssm-weight-stream-gpu.cpp', 'capture-loaded-main.cpp']:
            source = directory / name if name.startswith('ssm-') else Q / name
            # Root is a synthetic workspace, so all source coordinates are local.
            if name == 'capture-loaded-main.cpp': source = root / 'tools/qualification' / name
            rows.append(dict(file=str(source), arguments=['/opt/rocm/llvm/bin/clang++',
                '-x', 'hip', '--offload-arch=gfx1151', '-std=c++20',
                '-fno-fast-math', '-ffp-contract=off', '-c', str(source), '-o', name + '.o']))
    else:
        source = root / 'tools/qualification/ssm-weight-stream-probe.hip'
        for target in ['ssm_weight_stream.dir', 'ssm_weight_stream_sentinel.dir']:
            rows.append(dict(file=str(source), arguments=['/opt/rocm/llvm/bin/clang++',
                '-std=c++20', '--offload-arch=gfx1151', '-mno-cumode', '-O3',
                '-ffast-math', '-fno-finite-math-only', '-c', str(source),
                '-o', 'CMakeFiles/' + target + '/probe.hip.o']))
        for mode in ['normal', 'sanitized']:
            for name in ['test-entry.cpp', 'qwen_f16_projection.c', 'qwen_ssm_component.c']:
                source = directory / 'candidate/generated' / name if name.endswith('.cpp') else root / 'src/models' / name
                argv = ['clang++' if name.endswith('.cpp') else 'clang',
                        '-std=c++20' if name.endswith('.cpp') else '-std=c17', '-UNDEBUG']
                if mode == 'sanitized': argv += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie']
                rows.append(dict(file=str(source), arguments=argv + ['-c', str(source), '-o',
                    'CMakeFiles/ssm-weight-stream-entry-' + mode + '.dir/' + name + '.o']))
    return directory / 'compile_commands.json', rows


class BuildMethod(unittest.TestCase):
    def test_actual_compile_manifest_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for client in [False, True]:
                path, rows = fixture(root, client=client)
                path.write_text(json.dumps(rows))
                self.assertEqual(builder.commands(path, root, client=client), rows)
                defects = ['wrong_source', 'drop_unit', 'duplicate_unit', 'wrong_standard', 'no_output']
                defects += ['fast_oracle', 'wrong_target', 'not_HIP'] if client else ['CU_mode', 'no_WGP', 'wrong_target', 'wrong_role', 'no_sanitizer', 'no_asserts']
                for defect in defects:
                    bad = copy.deepcopy(rows)
                    argv = bad[0]['arguments']
                    if defect == 'wrong_source': bad[0]['file'] = '/outside/probe.hip'
                    elif defect == 'drop_unit': bad.pop()
                    elif defect == 'duplicate_unit': bad[-1] = copy.deepcopy(bad[0])
                    elif defect == 'wrong_standard': argv[argv.index('-std=c++20')] = '-std=c++17'
                    elif defect == 'no_output': argv.remove('-o')
                    elif defect == 'CU_mode': argv.append('-mcumode')
                    elif defect == 'no_WGP': argv.remove('-mno-cumode')
                    elif defect == 'wrong_target': argv[argv.index('--offload-arch=gfx1151')] = '--offload-arch=gfx1100'
                    elif defect == 'wrong_role': argv[-1] = 'CMakeFiles/wrong.dir/probe.o'
                    elif defect == 'no_sanitizer': bad[-1]['arguments'].remove('-fsanitize=address,undefined')
                    elif defect == 'no_asserts': bad[-1]['arguments'].remove('-UNDEBUG')
                    elif defect == 'fast_oracle': argv.append('-ffast-math')
                    else: argv[argv.index('hip')] = 'c++'
                    path.write_text(json.dumps(bad))
                    with self.subTest(client=client, defect=defect), self.assertRaises(ValueError):
                        builder.commands(path, root, client=client)

    def test_real_CTest_rows_must_not_be_missing_skipped_or_failed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'tests.xml'
            body = ''.join('<testcase name="' + n + '" status="run"/>' for n in sorted(builder.TESTS))
            path.write_text('<testsuite>' + body + '</testsuite>')
            self.assertEqual(builder.common.tests(path), 4)
            for bad in [body.replace('status="run"', 'status="notrun"', 1),
                        body.replace('/>', '><skipped/></testcase>', 1),
                        body.replace('/>', '><failure/></testcase>', 1), body + body,
                        body.replace('ssm-weight-stream-entry-normal', 'wrong-case')]:
                path.write_text('<testsuite>' + bad + '</testsuite>')
                with self.assertRaises(ValueError): builder.common.tests(path)

    def test_linked_images_require_both_targets_and_exclude_control(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            files = []
            for name in ['native', 'candidate', 'sentinel', 'unrelated']:
                file = root / name;file.write_bytes(('CPU image fixture ' + name).encode());files.append(file)
            audit = {'roles': {name: {'image_sha256': builder.sha(file)} for name, file in zip(['native', 'candidate', 'sentinel'], files)}}
            for indices, accepted in [([0, 1], True), ([0, 1, 3], True), ([0], False), ([1], False), ([0, 1, 1], False), ([0, 1, 2], False)]:
                with patch.object(builder, 'extract_codeobjects', return_value=[files[i] for i in indices]):
                    if accepted:
                        result = builder.client_images(root / 'not-an-executable', audit, root / 'unused')
                        self.assertFalse(result['actual_loaded_images_verified'])
                    else:
                        with self.assertRaises(ValueError): builder.client_images(root / 'unused', audit, root / 'unused')

    def test_gpu_visibility_fails_before_any_command(self):
        for key in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']:
            env = {k: '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']};env[key] = '0'
            with patch.dict(os.environ, env), patch.object(builder, 'inputs') as read, self.assertRaises(ValueError):
                builder.build('/unused-CPU-fixture')
            read.assert_not_called()

    def test_command_exit_and_timeout_are_actual_and_retained(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d);journal = []
            with self.assertRaises(SystemExit) as failed:
                builder.run_command(out, journal, 'real-exit7', [sys.executable, '-c', 'raise SystemExit(7)'])
            self.assertEqual(failed.exception.code, 7)
            self.assertEqual(journal[-1]['actual_exit_code'], 7)
            with self.assertRaises(SystemExit) as timed:
                builder.run_command(out, journal, 'real-timeout', [sys.executable, '-c', 'import time; time.sleep(30)'], timeout=.05)
            self.assertEqual(timed.exception.code, 124)
            self.assertIsNone(journal[-1]['actual_exit_code'])
            self.assertTrue(journal[-1]['timed_out'])


if __name__ == '__main__':
    unittest.main()
