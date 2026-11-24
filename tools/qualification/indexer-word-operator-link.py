# SPDX-License-Identifier: MIT
"""Link one full-array client from three unchanged numerical HIP objects."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

TESTS = {'indexer-word-launch-normal', 'indexer-word-launch-sanitized',
    'indexer-word-graph-normal', 'indexer-word-graph-sanitized',
    'indexer-word-review', 'indexer-query-pair-review', 'indexer-word-operator-link'}
COMPILES = {'indexer-word-gpu.cpp': 1, 'indexer-word-launch-adapter.cpp': 1,
    'indexer-word-launch.c': 5, 'qwen_indexer_pair.c': 5, 'qwen_indexer.c': 5,
    'qwen_launch.c': 1, 'test-indexer-word-launch.cpp': 2, 'test-indexer-word-graph.cpp': 2}
SYMBOLS = {
    'parent': '_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj',
    'candidate': '_ZN3lie8qwen_hip12indexer_word21IndexerWordMarkKernelEPjPKfPKjjjjjj',
    'carry': '_ZN12_GLOBAL__N_128IndexerQueryFloatCarry4ScoreEPKfPK6__halfPfjPKjjjjj',
}
FUNCTIONS = {
    'parent': '79d433f6b1c791d19d8693cdcf86c89430fa2e058d237acb5c06e7719f62107d',
    'candidate': 'fa94f3c6c5f8303651666ac1d7b5e531600748b35a92e946f3b161b0812d2c9f',
    'carry': '56f9347baaaa62fd3f2236d27edf74fa0d62b9b0155bc2f81366726787a161cf',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs(root):
    manifest = read(root/'source-inputs.json')
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Missing frozen client link inputs')
    for name, pin in manifest.items():
        rel = Path(name)
        if (rel.is_absolute() or '..' in rel.parts or str(rel) != name or
            not isinstance(pin, dict) or set(pin) != {'bytes', 'sha256'} or
            type(pin['bytes']) is not int or pin['bytes'] < 0):
            raise ValueError('Invalid client input contract')
        p = root/rel
        if (not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or
            not p.is_file() or p.stat().st_size != pin['bytes'] or sha(p) != pin['sha256']):
            raise ValueError('Frozen indexer client input differs: '+name)
    contract = read(root/'input-contract.json')
    for role in ('native', 'scorer', 'candidate'):
        p = root/'inputs'/(role+'.o')
        if sha(p) != contract['objects'][role]:
            raise ValueError('Imported numerical object changed: '+role)
    return contract


def tests(path):
    rows = ET.parse(path).getroot().findall('testcase')
    if len(rows) != len(TESTS) or {v.get('name') for v in rows} != TESTS:
        raise ValueError('Missing/extra actual client CTests')
    if any(v.get('status', 'run') != 'run' or any(v.find(k) is not None
        for k in ('failure', 'error', 'skipped')) for v in rows):
        raise ValueError('Client CTest failed or skipped')
    return len(rows)


def compiled(path, root):
    rows = read(path)
    counts = dict.fromkeys(COMPILES, 0)
    for row in rows:
        source = Path(row['file']).resolve()
        name = source.name
        expected = (path.parent/name if name == 'indexer-word-gpu.cpp' else
            root/'src/models'/name if name in ('qwen_indexer_pair.c', 'qwen_indexer.c', 'qwen_launch.c')
            else root/'tools/qualification'/name)
        if name not in counts or source != expected.resolve():
            raise ValueError('Unplanned compile unit: '+str(source))
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        standard = '-std=c17' if name.endswith('.c') else '-std=c++20'
        if standard not in argv:
            raise ValueError('Missing required language standard')
        if name == 'indexer-word-gpu.cpp':
            if '--offload-arch=gfx1151' not in argv or '-ffp-contract=off' not in argv or '-fno-fast-math' not in argv:
                raise ValueError('Wrong host fixture target/math flags')
        if name.startswith('test-') and '-UNDEBUG' not in argv:
            raise ValueError('Fixture assertions disabled')
        counts[name] += 1
    if counts != COMPILES:
        raise ValueError('Actual compile-unit counts differ')
    return rows


def inspect(root, destination):
    from hip_codeobjects import verify_expected_codeobjects
    import importlib.util
    spec = importlib.util.spec_from_file_location('word_images', root/'tools/qualification/review-indexer-word.py')
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    for role, digest in review.IMAGES.items():
        if sha(root/'inputs'/('expected-'+role+'.hsaco')) != digest:
            raise ValueError('Wrong complete image role: '+role)
    roles = {role: dict(path=str(root/'inputs'/('expected-'+role+'.hsaco')),
        symbol=SYMBOLS[role], function_sha256=FUNCTIONS[role]) for role in SYMBOLS}
    binary = root/'build/client/lie-indexer-word-qualify'
    result = verify_expected_codeobjects(binary, destination, roles)
    actual = {sha(p) for p in destination.glob('co*.hsaco')}
    if actual != set(review.IMAGES.values()):
        raise ValueError('Unexpected numerical code image in complete client')
    host = subprocess.check_output(['nm', str(binary)], text=True)
    if '__wrap_hipLaunchKernel' not in host:
        raise ValueError('Private enqueue interceptor is absent')
    return result


def link(root):
    root = root.resolve()
    if any(os.environ.get(k) != '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')):
        raise ValueError('Client link must keep GPU visibility masked')
    inputs(root)
    out = root/'build'
    out.mkdir(exist_ok=False)
    journal = []
    def run(name, argv, timeout=600):
        with (out/(name+'.stdout')).open('xb') as stdout, (out/(name+'.stderr')).open('xb') as stderr:
            result = subprocess.run(list(map(str, argv)), cwd=root, stdout=stdout,
                stderr=stderr, timeout=timeout)
        journal.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=result.returncode))
        (out/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if result.returncode:
            raise SystemExit(result.returncode)
    cmake = out/'client'
    configure = ['/usr/bin/cmake', '-S', root/'tools/qualification/indexer_word_operator',
        '-B', cmake, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3']
    for role in ('native', 'scorer', 'candidate'):
        configure.append('-DLIE_INDEXER_'+role.upper()+'_OBJECT='+str(root/'inputs'/(role+'.o')))
    run('configure', configure)
    run('compile-host-client', ['/usr/bin/cmake', '--build', cmake, '--parallel', '2'])
    run('focused-CTest', ['/usr/bin/ctest', '--test-dir', cmake, '--output-on-failure',
        '--output-junit', out/'focused-tests.xml'])
    n = tests(out/'focused-tests.xml')
    commands = compiled(cmake/'compile_commands.json', root)
    sys.path.insert(0, str(root/'tools/qualification'))
    images = inspect(root, out/'linked-images')
    binary = cmake/'lie-indexer-word-qualify'
    run('masked-build-info', [binary, '--build-info'], 20)
    info = read(out/'masked-build-info.stdout')
    if (info.get('operator') != 'indexer-word-mark' or info.get('model_inference') is not False or
        info.get('same_scorer') is not True or info.get('distinct_marks') is not True or
        info.get('contexts') != [8192, 32768, 131072, 262144] or info.get('numeric_cases') != 24):
        raise ValueError('Complete qualifier identity differs')
    inputs(root)
    receipt = dict(passed=True, GPU_used=False, model_inference=False,
        numerical_GPU_qualified=False, performance_measured=False, new_numerical_compilations=0,
        actual_compile_units=len(commands), actual_CTests=n, compile_commands=commands,
        exact_linked_images=images, sentinel_linked=False, journal=journal,
        binary=dict(path='build/client/lie-indexer-word-qualify', sha256=sha(binary),
            bytes=binary.stat().st_size, build_info=info), normal_default_changed=False, future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(passed=True, actual_compile_units=len(commands), actual_CTests=n,
        new_numerical_compilations=0, GPU_used=False)))


if __name__ == '__main__':
    link(Path(sys.argv[1]))
