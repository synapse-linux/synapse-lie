# SPDX-License-Identifier: MIT
"""Build-receipt intake/refusal methods, never an executed HIP/CTest claim."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('word_build', Q/'indexer-word-build.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Build(unittest.TestCase):
    def test_frozen_bytes_symlinks_and_unsafe_input_names(self):
        with tempfile.TemporaryDirectory(prefix='indexer-build-input-') as tmp:
            root = Path(tmp)
            (root/'inputs').mkdir()
            control = root/'inputs/native.hsaco'
            control.write_bytes(b'parser fixture, not an AMDGPU image')
            (root/'input-contract.json').write_text(json.dumps({'native_image_sha256':m.sha(control)}))
            manifest = {str(p.relative_to(root)):dict(bytes=p.stat().st_size, sha256=m.sha(p))
                        for p in [control, root/'input-contract.json']}
            def put(j):(root/'source-inputs.json').write_text(json.dumps(j))
            put(manifest)
            m.inputs(root)
            for name, pin in [('../outside', next(iter(manifest.values()))),
                    ('/tmp/outside', next(iter(manifest.values()))),
                    ('inputs//native.hsaco', next(iter(manifest.values())))]:
                bad = copy.deepcopy(manifest);bad[name] = pin;put(bad)
                with self.assertRaises(ValueError):m.inputs(root)
            for key, value in [('bytes', True), ('bytes', -1), ('bytes', 1), ('sha256', '0'*64)]:
                bad = copy.deepcopy(manifest);bad['inputs/native.hsaco'][key] = value;put(bad)
                with self.assertRaises(ValueError):m.inputs(root)
            put(manifest)
            control.rename(root/'actual-control')
            control.symlink_to(root/'actual-control')
            with self.assertRaises(ValueError):m.inputs(root)

    def test_expected_ctest_names_failures_skips_and_duplicates(self):
        with tempfile.TemporaryDirectory(prefix='indexer-build-tests-') as tmp:
            path = Path(tmp)/'tests.xml'
            def valid():
                root = ET.Element('testsuite')
                for name in sorted(m.TESTS):ET.SubElement(root, 'testcase', name=name, status='run')
                return root
            def write(root):ET.ElementTree(root).write(path)
            root = valid();write(root)
            self.assertEqual(m.tests(path), 7)
            for tag in ('failure', 'error', 'skipped'):
                root = valid();ET.SubElement(root[0], tag);write(root)
                with self.assertRaises(ValueError):m.tests(path)
            for mode in ('missing', 'extra', 'duplicate', 'notrun'):
                root = valid()
                if mode == 'missing':root.remove(root[0])
                elif mode == 'extra':ET.SubElement(root, 'testcase', name='extra', status='run')
                elif mode == 'duplicate':root[0].set('name', root[1].get('name'))
                else:root[0].set('status', 'notrun')
                write(root)
                with self.assertRaises(ValueError):m.tests(path)

    def test_exact_compile_sources_counts_flags_and_roles(self):
        with tempfile.TemporaryDirectory(prefix='indexer-build-commands-') as tmp:
            root = Path(tmp);private = root/'build/private';private.mkdir(parents=True)
            path = private/'compile_commands.json'
            rows = []
            for name, prefix, count in [
                ('test_qwen_indexer_word.c', root/'tests', 2),
                ('header_probe.cpp', root/'tools/qualification/indexer_word', 1),
                ('test_qwen_indexer_word_entry.cpp', root/'tests', 2),
                ('qwen_indexer.c', root/'src/models', 2), ('qwen_indexer_pair.c', root/'src/models', 2),
                ('indexer-word-mark.hip', private/'host-contract/composed', 1),
                ('indexer-word-sentinel.hip', private/'sentinel', 1)]:
                for _ in range(count):
                    argv = ['cc', '-std=c17' if name.endswith('.c') else '-std=c++20', '-UNDEBUG']
                    if name.endswith('.hip'):
                        role = 'candidate' if name == 'indexer-word-mark.hip' else 'sentinel'
                        argv += ['--offload-arch=gfx1151', '-ffast-math', '-fno-finite-math-only',
                                 '-o', str(private/('indexer_word_'+role+'.dir')/(name+'.o'))]
                    rows.append(dict(file=str(prefix/name), arguments=argv))
            def put(j):path.write_text(json.dumps(j))
            put(rows);self.assertEqual(len(m.commands(path)), 11)
            malformed = [rows[:-1], rows+[rows[0]]]
            for index in (0, 9, 10):
                bad = copy.deepcopy(rows);bad[index]['file'] = str(root/'wrong'/Path(bad[index]['file']).name)
                malformed.append(bad)
            for flag in ('-std=c++20', '--offload-arch=gfx1151', '-ffast-math', '-fno-finite-math-only'):
                bad = copy.deepcopy(rows);bad[9]['arguments'].remove(flag);malformed.append(bad)
            bad = copy.deepcopy(rows);bad[0]['arguments'].remove('-UNDEBUG');malformed.append(bad)
            bad = copy.deepcopy(rows);bad[9]['arguments'].append('-mcumode');malformed.append(bad)
            bad = copy.deepcopy(rows);bad[9]['arguments'][-1] = str(private/'indexer_word_sentinel.dir/wrong.o')
            malformed.append(bad)
            for bad in malformed:
                put(bad)
                with self.assertRaises(ValueError):m.commands(path)


if __name__ == '__main__':
    unittest.main()
