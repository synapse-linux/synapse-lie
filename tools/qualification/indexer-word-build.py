# SPDX-License-Identifier: MIT
"""Two masked private HIP compiles plus actual focused CTests and static audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

TESTS = {'indexer-word-normal', 'indexer-word-sanitized', 'indexer-word-cxx20',
    'indexer-word-entry-normal', 'indexer-word-entry-sanitized',
    'indexer-word-sentinel-composition', 'indexer-word-static-audit-controls'}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(root):
    manifest = json.loads((root/'source-inputs.json').read_bytes())
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Missing frozen indexer build inputs')
    for name, pin in manifest.items():
        rel = Path(name)
        if (not isinstance(name, str) or rel.is_absolute() or '..' in rel.parts or
                str(rel) != name or not isinstance(pin, dict) or set(pin) != {'bytes', 'sha256'} or
                type(pin['bytes']) is not int or pin['bytes'] < 0 or
                not isinstance(pin['sha256'], str) or len(pin['sha256']) != 64 or
                any(c not in '0123456789abcdef' for c in pin['sha256'])):
            raise ValueError('Invalid frozen build input contract')
        p = root/rel
        if (any(q.is_symlink() for q in (p, *p.parents) if q != root.parent) or
                not p.is_file() or p.stat().st_size != pin['bytes'] or sha(p) != pin['sha256']):
            raise ValueError('Frozen indexer build input differs: '+name)
    contract = json.loads((root/'input-contract.json').read_bytes())
    if sha(root/'inputs/native.hsaco') != contract['native_image_sha256']:
        raise ValueError('Wrong imported native indexer control')
    return contract


def tests(path, expected=TESTS):
    rows = ET.parse(path).getroot().findall('testcase')
    if len(rows) != len(expected) or {r.get('name') for r in rows} != expected:
        raise ValueError('Missing or extra actual indexer CTest cases')
    if any(r.get('status', 'run') != 'run' or any(r.find(t) is not None
            for t in ('failure', 'error', 'skipped')) for r in rows):
        raise ValueError('Indexer CTest failed or skipped')
    return len(rows)


def commands(path):
    rows = json.loads(Path(path).read_bytes())
    root = Path(path).resolve().parents[2]
    expected = {'test_qwen_indexer_word.c': 2, 'header_probe.cpp': 1,
        'test_qwen_indexer_word_entry.cpp': 2, 'qwen_indexer.c': 2,
        'qwen_indexer_pair.c': 2, 'indexer-word-mark.hip': 1,
        'indexer-word-sentinel.hip': 1}
    actual = {k: 0 for k in expected}
    sources = {name:root/'tests'/name for name in
               ['test_qwen_indexer_word.c', 'test_qwen_indexer_word_entry.cpp']}
    sources.update({name:root/'src/models'/name for name in ['qwen_indexer.c', 'qwen_indexer_pair.c']})
    sources['header_probe.cpp'] = root/'tools/qualification/indexer_word/header_probe.cpp'
    sources['indexer-word-mark.hip'] = Path(path).parent/'host-contract/composed/indexer-word-mark.hip'
    sources['indexer-word-sentinel.hip'] = Path(path).parent/'sentinel/indexer-word-sentinel.hip'
    for row in rows:
        name = Path(row['file']).name
        if name not in expected or Path(row['file']).resolve() != sources[name].resolve():
            raise ValueError('Unexpected indexer translation unit')
        actual[name] += 1
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        standard = '-std=c17' if name.endswith('.c') else '-std=c++20'
        if standard not in argv:
            raise ValueError('Required C17/C++20 standard missing')
        if name.endswith('.hip'):
            if ('-mcumode' in argv or '--offload-arch=gfx1151' not in argv or
                    '-ffast-math' not in argv or '-fno-finite-math-only' not in argv):
                raise ValueError('Private indexer target/math flags differ')
            role = 'candidate' if name == 'indexer-word-mark.hip' else 'sentinel'
            if ('indexer_word_'+role+'.dir') not in argv[argv.index('-o')+1]:
                raise ValueError('Wrong private indexer object role')
        elif name != 'header_probe.cpp' and '-UNDEBUG' not in argv:
            raise ValueError('Host contract assertions disabled')
    if actual != expected:
        raise ValueError('Actual compile-unit coverage differs')
    return rows


def build(root):
    root = root.resolve()
    if not all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')):
        raise ValueError('GPU visibility must be masked')
    contract = inputs(root)
    out = root/'build'
    out.mkdir(exist_ok=False)
    journal = []
    def run(name, argv, timeout=1200):
        code, timed_out = None, False
        with (out/(name+'.stdout')).open('xb') as stdout, (out/(name+'.stderr')).open('xb') as stderr:
            try:
                code = subprocess.run(argv, cwd=root, stdout=stdout,
                    stderr=stderr, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        journal.append(dict(name=name, argv=list(map(str, argv)),
            actual_exit_code=code, timed_out=timed_out))
        (out/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if timed_out:
            raise TimeoutError('Owned indexer build command timed out: '+name)
        if code:
            raise SystemExit(code)
    cmake = out/'private'
    run('configure', ['/usr/bin/cmake', '-S', str(root/'tools/qualification/indexer_word_build'),
        '-B', str(cmake), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3'])
    run('compile', ['/usr/bin/cmake', '--build', str(cmake), '--parallel', '2'])
    run('CTest', ['/usr/bin/ctest', '--test-dir', str(cmake), '--output-on-failure',
        '--output-junit', str(out/'private-tests.xml')])
    n = tests(out/'private-tests.xml')
    compiled = commands(cmake/'compile_commands.json')
    objects = {}
    for role, filename in [('candidate', 'indexer-word-mark.hip.o'), ('sentinel', 'indexer-word-sentinel.hip.o')]:
        found = list((cmake/'CMakeFiles'/('indexer_word_'+role+'.dir')).rglob(filename))
        if len(found) != 1:
            raise ValueError('Missing exact private indexer object: '+role)
        target = out/(role+'.o')
        shutil.copyfile(found[0], target)
        objects[role] = target
    run('static-audit', [sys.executable, '-B', str(root/'tools/qualification/indexer-word-audit.py'),
        '--native-image', str(root/'inputs/native.hsaco'), '--sentinel-object', str(objects['sentinel']),
        '--candidate-object', str(objects['candidate']), '--contract', str(root/'input-contract.json'),
        '--output', str(out/'numerical-images')], 300)
    audit = json.loads((out/'numerical-images/ISA-audit.json').read_bytes())
    inputs(root)
    receipt = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
        numerical_GPU_qualified=False, performance_measured=False, normal_default_changed=False,
        actual_private_HIP_compilations=2, selected_native_compilations=0, actual_CTests=n,
        source_manifest_sha256=sha(root/'source-inputs.json'), contract=contract,
        actual_compile_commands=compiled, journal=journal, static_audit=audit,
        sentinel_linked=False, client_linked=False, future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(passed=True, actual_CTests=n, actual_private_HIP_compilations=2,
                         GPU_used=False, model_inference=False)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    build(ap.parse_args().root)
