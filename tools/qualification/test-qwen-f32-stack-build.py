# SPDX-License-Identifier: MIT
"""CPU build-method controls; no target build, GPU or numerical qualification."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import qwen_f32_stack_build as builder


class BuildMethods(unittest.TestCase):
    def test_dependency_records_include_system_headers_and_ignore_ld_phony_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dep = root / 'client.d'
            dep.write_text('client.o: source.c \\\n  /usr/include/stdio.h a\\ b.h source.c\n\nsource.c:\n\n/usr/include/stdio.h:\n')
            self.assertEqual(builder.dependencies(dep, root), sorted([
                str(root / 'source.c'), '/usr/include/stdio.h', str(root / 'a b.h')]))
            for text in ['empty', 'x:', 'x: input\ny: unexpected\n']:
                dep.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    builder.dependencies(dep, root)

    def test_preprocessor_discovery_keeps_every_codegen_define(self):
        argv = ['/usr/bin/c++', '-DHC_DEFAULT=1', '-I/source', '-O2', '-O2',
                '-std=c++20', '-g', '-o', '/owned/object.o', '-c', '/source/loader.cpp',
                '-MD', '-MF', '/owned/object.d']
        discovered = builder.preprocessing(argv, '/owned/before.d')
        self.assertEqual(discovered, ['/usr/bin/c++', '-DHC_DEFAULT=1', '-I/source',
            '-O2', '-O2', '-std=c++20', '-g', '/source/loader.cpp', '-M', '-MF', '/owned/before.d'])
        self.assertEqual(argv.count('-O2'), 2)
        for option in ['-c', '-o', '-MD', '-MF']:
            bad = argv.copy();bad.remove(option)
            with self.subTest(option=option), self.assertRaises(ValueError):
                builder.preprocessing(bad, '/owned/before.d')
        bad = argv.copy();bad[bad.index('-MD')] = '-MMD'
        with self.assertRaises(ValueError): builder.preprocessing(bad, '/owned/before.d')

    def test_explicit_inputs_preserve_reached_old_frontend_and_sdk_coordinates(self):
        compile = dict(argv=['/usr/bin/c++', '-I/retained/include', '-c',
            '/retained/loader.cpp', '-o', '<BUILD_ROOT>/parent/loader.o'], cwd='/retained/runtime')
        link = dict(argv=['/usr/bin/c++', 'frontend.o', 'libcore.a', '/sdk/libhipblas.so.3.2',
            '<BUILD_ROOT>/parent/model.a', '-o', '<BUILD_ROOT>/parent/client',
            '-Wl,-Map=<BUILD_ROOT>/parent/client.map'], cwd='/retained/frontend')
        fixture = dict(compile=dict(argv=['/usr/bin/cc', '-c', '<SOURCE_ROOT>/fixture.c',
            '-o', '<BUILD_ROOT>/fixture.o']), link=link)
        recipe = dict(matched_arms={'parent': dict(compile=compile, link=[link])})
        found = builder.explicit_inputs(recipe, fixture, Path('/owned/source'), Path('/owned/source/build'))
        self.assertEqual(found, {'/usr/bin/c++', '/usr/bin/cc', '/retained/loader.cpp',
            '/retained/frontend/frontend.o', '/retained/frontend/libcore.a', '/sdk/libhipblas.so.3.2'})

    def test_real_archive_changes_one_member_and_preserves_order_and_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in [('head.o', b'head CPU metadata'),
                               ('device_model.cpp.o', b'old loader CPU metadata'),
                               ('tail.o', b'tail CPU metadata')]:
                (root / name).write_bytes(data)
            old = root / 'parent.a'
            subprocess.run(['/usr/bin/ar', 'rc', str(old), 'head.o', 'device_model.cpp.o', 'tail.o'],
                           cwd=root, check=True, capture_output=True)
            pin = builder.sha(old)
            changed = root / 'changed';changed.mkdir()
            member = changed / 'device_model.cpp.o';member.write_bytes(b'new loader CPU metadata')
            journal = []
            call = lambda name, argv: builder.run(root, journal, name, argv, root)
            proof = builder.archive_replacement(old, changed / 'model.a', member, call)
            self.assertEqual(proof['member_order'], ['head.o', 'device_model.cpp.o', 'tail.o'])
            self.assertTrue(proof['other_members_exact'])
            self.assertEqual(proof['changed_members'], ['device_model.cpp.o'])
            self.assertEqual(builder.sha(old), pin)
            self.assertTrue(all(row['actual_exit_code'] == 0 for row in journal))
            with self.assertRaises(ValueError):
                builder.archive_replacement(old, changed / 'model.a', member, call)

    def test_unrelated_real_archive_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'device_model.cpp.o').write_bytes(b'old CPU loader metadata')
            (root / 'kept.o').write_bytes(b'keep CPU metadata')
            old = root / 'parent.a'
            subprocess.run(['/usr/bin/ar', 'rc', str(old), 'device_model.cpp.o', 'kept.o'],
                           cwd=root, check=True, capture_output=True)
            child = root / 'private';child.mkdir()
            member = child / 'device_model.cpp.o';member.write_bytes(b'new CPU loader metadata')
            (child / 'kept.o').write_bytes(b'accidental unrelated change')
            journal = []
            def changed_call(name, argv):
                output = builder.run(root, journal, name, argv, root)
                if name == 'archive-bind-loader':
                    subprocess.run(['/usr/bin/ar', 'r', str(child / 'model.a'), str(child / 'kept.o')],
                                   check=True, capture_output=True)
                return output
            with self.assertRaisesRegex(ValueError, 'Unexpected changed archive member: kept.o'):
                builder.archive_replacement(old, child / 'model.a', member, changed_call)

    def test_image_multiset_refuses_missing_extra_and_duplicate_module(self):
        images = ['a' * 64, 'b' * 64, 'a' * 64]
        builder.check_images(list(reversed(images)), images)
        for bad in [images[:-1], images + ['c' * 64], ['a' * 64, 'b' * 64, 'b' * 64]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError): builder.check_images(bad, images)

    def test_actual_command_failure_and_timeout_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);journal = []
            with self.assertRaises(SystemExit) as failure:
                builder.run(root, journal, 'failed-child', [sys.executable, '-c',
                    'import sys;sys.stderr.write("original failure\\n");sys.exit(7)'], root)
            self.assertEqual(failure.exception.code, 7)
            self.assertEqual(journal[-1]['actual_exit_code'], 7)
            self.assertEqual((root / 'failed-child.stderr').read_text(), 'original failure\n')
            retained = (root / 'commands.json').read_bytes()
            with self.assertRaises(FileExistsError):
                builder.run(root, journal, 'failed-child', [sys.executable, '-c', 'pass'], root)
            self.assertEqual((root / 'commands.json').read_bytes(), retained)
            with self.assertRaises(SystemExit) as failure:
                builder.run(root, journal, 'timed-child', [sys.executable, '-c',
                    'import time;time.sleep(10)'], root, timeout=0.1)
            self.assertEqual(failure.exception.code, 124)
            self.assertIsNone(journal[-1]['actual_exit_code'])
            self.assertTrue(journal[-1]['timed_out'])
            with self.assertRaises(SystemExit) as failure:
                builder.run(root, journal, 'absent-child', ['/definitely-missing-lie-tool'], root)
            self.assertEqual(failure.exception.code, 127)
            self.assertIsNone(journal[-1]['actual_exit_code'])
            self.assertIsNotNone(journal[-1]['launch_error'])
            self.assertEqual(json.loads((root / 'commands.json').read_text()), journal)

    def test_model_payload_is_refused_before_hashing_and_inputs_cannot_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(builder.hashlib, 'file_digest') as digest:
                with self.assertRaises(ValueError): builder.sha(root / 'model.gguf')
                with self.assertRaises(ValueError): builder.check_file(root / 'model.safetensors', 'a' * 64)
                digest.assert_not_called()
            source = root / 'header.h';source.write_text('CPU header metadata')
            pin = builder.sha(source)
            self.assertEqual(builder.check_file(source, pin)['sha256'], pin)
            source.write_text('changed CPU header metadata')
            with self.assertRaises(ValueError): builder.check_file(source, pin)

    def test_unmasked_and_unadmitted_build_cannot_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'workspace';root.mkdir()
            with patch.dict(os.environ, {key: '' for key in builder.MASKS}), self.assertRaises(ValueError):
                builder.build(root)
            with patch.dict(os.environ, {key: '-1' for key in builder.MASKS}), self.assertRaises(FileNotFoundError):
                builder.build(root)
            self.assertFalse((root / 'build').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
