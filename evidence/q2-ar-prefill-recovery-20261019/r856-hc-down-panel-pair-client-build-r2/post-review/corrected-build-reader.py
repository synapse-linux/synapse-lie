# SPDX-License-Identifier: MIT
"""Link the existing HC operator fixture with two pinned numerical objects."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(root):
    manifest = read(root.parent/'workspace-inputs.json')
    for name, record in manifest.items():
        path = root/name
        assert path.is_file() and not path.is_symlink(), name
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
    contract = read(root/'component-contract.json')
    assert contract['schema'] == 'lie.hc-down-panel-pair-client-build.v1'
    for name, digest in contract['imported_sha256'].items():
        assert sha(root/name) == digest, name
    return contract


def tests(path):
    rows = ET.parse(path).getroot().findall('.//testcase')
    assert len(rows) == 1 and rows[0].get('name') == 'hc-down-panel-pair-real-reader'
    assert rows[0].get('status', 'run') == 'run'
    assert not any(rows[0].find(tag) is not None for tag in ['failure', 'error', 'skipped'])
    return 1


def commands(path, root):
    rows = read(path)
    expected = {'hc-down-panel-pair-gpu.cpp', 'capture-loaded-main.cpp',
                'qwen_hc.c', 'qwen_hc_state.c', 'qwen_token_ops.c'}
    assert len(rows) == 5 and {Path(row['file']).name for row in rows} == expected
    for row in rows:
        source = Path(row['file']).resolve()
        parent = root/'src/models' if source.suffix == '.c' else root/'tools/qualification'
        assert source == (parent/source.name).resolve()
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        assert ('-std=c17' if source.suffix == '.c' else '-std=c++20') in argv
        if source.name == 'hc-down-panel-pair-gpu.cpp':
            assert argv[0]=='/opt/rocm/llvm/bin/clang++' and '--offload-arch=gfx1151' in argv
            assert any(argv[i:i+2]==['-x','hip'] for i in range(len(argv)-1))
        elif source.name == 'capture-loaded-main.cpp':
            assert argv[0]=='/usr/bin/c++' and not any(a.startswith('--offload-arch') for a in argv)
        else:
            assert argv[0]=='/usr/bin/cc'
        if source.name == 'hc-down-panel-pair-gpu.cpp':
            assert '-fno-fast-math' in argv and '-ffp-contract=off' in argv
    return rows


def linked_images(root, binary, destination, contract):
    sys.path.insert(0, str(root/'tools/qualification'))
    from hip_codeobjects import verify_expected_codeobjects
    roles = {role: dict(path=str(root/'inputs/panel-pair.hsaco'), symbol=symbol,
                       function_sha256=contract['function_sha256'][role])
             for role, symbol in contract['function_symbols'].items()}
    return verify_expected_codeobjects(binary, destination, roles)


def build(root):
    root = Path(root).resolve()
    assert all(os.environ.get(key) == '-1' for key in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    contract = inputs(root)
    output = root/'build'
    output.mkdir(exist_ok=False)
    cmake = output/'component'
    journal = []

    def run(name, argv, timeout=900):
        code, timed_out = None, False
        with (output/(name+'.stdout')).open('xb') as out, (output/(name+'.stderr')).open('xb') as err:
            try:
                code = subprocess.run(argv, cwd=root, stdout=out, stderr=err, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        journal.append(dict(name=name, argv=argv, actual_exit_code=code, timed_out=timed_out))
        (output/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if timed_out:
            raise TimeoutError('Owned HC client build timed out: '+name)
        if code:
            raise SystemExit(code)

    run('configure', ['/usr/bin/cmake', '-S', str(root/'tools/qualification/hc_down_panel_pair_component'),
        '-B', str(cmake), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3',
        '-DLIE_NUMERICAL_OBJECT='+str(root/'inputs/panel-pair.o'),
        '-DLIE_NUMERICAL_SHA256='+contract['imported_sha256']['inputs/panel-pair.o'],
        '-DLIE_FALLBACK_OBJECT='+str(root/'inputs/fallback.o'),
        '-DLIE_FALLBACK_SHA256='+contract['imported_sha256']['inputs/fallback.o'],
        '-DLIE_HCD_NATIVE_SYMBOL='+contract['function_symbols']['parent'],
        '-DLIE_HCD_PANEL_PAIR_SYMBOL='+contract['function_symbols']['candidate']])
    run('compile', ['/usr/bin/cmake', '--build', str(cmake), '--parallel', '2'])
    run('CTest', ['/usr/bin/ctest', '--test-dir', str(cmake), '--output-on-failure',
                  '--output-junit', str(output/'component-tests.xml')], 600)
    tests(output/'component-tests.xml')
    compiled = commands(cmake/'compile_commands.json', root)
    binary = cmake/'lie-hc-down-panel-pair-qualify'
    images = linked_images(root, binary, output/'linked-images', contract)
    run('build-info', [str(binary), '--build-info'], 60)
    info = read(output/'build-info.stdout')
    assert info['synthetic'] and not info['model_inference'] and info['operator'] == 'hc-down-panel-pair'
    inputs(root)
    result = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        numerical_translation_units_compiled=0, fixture_HIP_translation_units_compiled=1, host_CPP_translation_units_compiled=1,
        C17_translation_units_compiled=3, actual_CTests=1, client_linked=True,
        actual_compile_commands=compiled, journal=journal, contract=contract,
        exact_linked_images=images, numerical_GPU_qualified=False,
        performance_measured=False, normal_default_changed=False, future_grant=False,
        binary=dict(path=str(binary.relative_to(root)), bytes=binary.stat().st_size,
                    sha256=sha(binary), build_info=info))
    (output/'build-receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in
                     ['contract', 'journal', 'actual_compile_commands', 'exact_linked_images']}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parent)
