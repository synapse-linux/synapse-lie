# SPDX-License-Identifier: MIT
"""One private HC HIP translation unit, actual CPU CTests and static audit.

Run only under a separately admitted GPU-masked owned build keeper. Does not
stage, acquire ownership, link a GPU client, run inference or promote defaults.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

TESTS = {'hc-down-panel-pair-entry-normal', 'hc-down-panel-pair-entry-sanitized',
         'hc-down-panel-pair-graph-normal', 'hc-down-panel-pair-graph-sanitized',
         'hc-down-panel-pair-composition', 'hc-down-panel-pair-audit-controls'}
NATIVE_IMAGE_SHA256 = '96caa1373a8bf27506c2e46080aea7ab71570c8e1d5c290ae5a60d2491aff0e9'
NATIVE_FUNCTION_SHA256 = '2c4f0be9f6476db57b290f216f741a658c6dde68f255e66801c12631557267f1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def inputs(root):
    manifest = read(root/'source-inputs.json')
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Missing frozen HC source input manifest')
    for name, pin in manifest.items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or str(relative) != name or
                not isinstance(pin, dict) or set(pin) != {'bytes','sha256'} or
                type(pin['bytes']) is not int or pin['bytes'] < 0 or
                not isinstance(pin['sha256'], str) or len(pin['sha256']) != 64 or
                any(c not in '0123456789abcdef' for c in pin['sha256'])):
            raise ValueError('Invalid frozen HC source input record')
        path = root/name
        if (not path.is_file() or path.is_symlink() or
                path.stat().st_size != pin['bytes'] or sha(path) != pin['sha256']):
            raise ValueError('Frozen HC source/control differs: '+name)
    contract = read(root/'input-contract.json')
    if (contract['schema'] != 'lie.hc-down-panel-pair-build-input.v1' or
            contract['native_image_sha256'] != NATIVE_IMAGE_SHA256 or
            contract['native_function_sha256'] != NATIVE_FUNCTION_SHA256 or
            sha(root/'inputs/native.hsaco') != NATIVE_IMAGE_SHA256):
        raise ValueError('Actual-model HC control identity differs')
    return contract


def tests(path):
    rows = ET.parse(path).getroot().findall('.//testcase')
    if len(rows) != 6 or {row.get('name') for row in rows} != TESTS:
        raise ValueError('Missing, extra or duplicate actual HC CTest')
    if any(row.get('status', 'run') != 'run' or any(row.find(tag) is not None
           for tag in ['failure', 'error', 'skipped']) for row in rows):
        raise ValueError('An HC CTest failed or skipped')
    return len(rows)


def commands(path):
    rows = read(path)
    if len(rows) != 17:
        raise ValueError('Expected one HIP and sixteen C17/C++20 units')
    root = Path(path).resolve().parents[2]
    expected = {name:root/'src/models'/name
                for name in ['qwen_hc.c','qwen_hc_state.c','qwen_token_ops.c']}
    for name in ['test-hc-down-panel-pair.c','hc-down-panel-pair-probe.hip']:
        expected[name] = root/'tools/qualification'/name
    expected['test-hc-down-panel-pair-entry.cpp'] = Path(path).parent/'test-hc-down-panel-pair-entry.cpp'
    census = {}
    for row in rows:
        source = Path(row['file'])
        if source.name not in expected or source.resolve() != expected[source.name].resolve():
            raise ValueError('Unexpected HC source path')
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        expected_standard = '-std=c17' if source.suffix == '.c' else '-std=c++20'
        if expected_standard not in argv:
            raise ValueError('Required C17/C++20 standard missing')
        census[source.name] = census.get(source.name, 0)+1
        if source.suffix == '.hip':
            if (source.name != 'hc-down-panel-pair-probe.hip' or
                    '--offload-arch=gfx1151' not in argv or '-mcumode' in argv or
                    '-ffast-math' not in argv or '-fno-finite-math-only' not in argv or
                    '-O3' not in argv):
                raise ValueError('Private HC numerical target/math flags differ')
            if 'hc_down_panel_pair.dir' not in argv[argv.index('-o')+1]:
                raise ValueError('Wrong private numerical object role')
        elif source.name not in {'qwen_hc.c','qwen_hc_state.c','qwen_token_ops.c',
                                 'test-hc-down-panel-pair.c','test-hc-down-panel-pair-entry.cpp'}:
            raise ValueError('Unexpected host source compiled')
        elif '-UNDEBUG' not in argv:
            raise ValueError('HC host assertions are disabled')
        else:
            target = argv[argv.index('-o')+1]
            sanitized = '-sanitized.dir' in target
            if sanitized != ('-fsanitize=address,undefined' in argv):
                raise ValueError('Actual HC sanitizer mode differs')
            if sanitized and not all(flag in argv for flag in
                    ['-fno-omit-frame-pointer','-fno-pie']):
                raise ValueError('Actual HC sanitizer support flags missing')
    if census != {'hc-down-panel-pair-probe.hip': 1,
                  'qwen_hc.c': 4, 'qwen_hc_state.c': 4, 'qwen_token_ops.c': 4,
                  'test-hc-down-panel-pair.c': 2, 'test-hc-down-panel-pair-entry.cpp': 2}:
        raise ValueError('Actual HC translation-unit census differs')
    return rows


def audit_signature(result):
    """Replays use different raw-text paths; complete machine/ABI facts stay exact."""
    signature = copy.deepcopy(result)
    for role in ['parent', 'candidate']:
        del signature['resources'][role]['disassembly_sha256']
    return signature


def build(root):
    root = Path(root).resolve()
    if not all(os.environ.get(key) == '-1' for key in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']):
        raise ValueError('GPU visibility must be masked')
    contract = inputs(root)
    output = root/'build'
    output.mkdir(exist_ok=False)
    journal = []

    def run(name, argv, timeout=1200):
        code, timed_out = None, False
        with (output/(name+'.stdout')).open('xb') as stdout, (output/(name+'.stderr')).open('xb') as stderr:
            try:
                code = subprocess.run(argv, cwd=root, stdout=stdout, stderr=stderr, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        journal.append(dict(name=name, argv=argv, actual_exit_code=code, timed_out=timed_out))
        (output/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if timed_out:
            raise TimeoutError('Owned HC build command timed out: '+name)
        if code:
            raise SystemExit(code)

    cmake = output/'private'
    run('configure', ['/usr/bin/cmake','-S',str(root/'tools/qualification/hc_down_panel_pair'),
        '-B',str(cmake),'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3',
        '-DLIE_HCD_REFERENCE_IMAGE='+str(root/'inputs/native.hsaco'),
        '-DLIE_HCD_REFERENCE_IMAGE_SHA256='+NATIVE_IMAGE_SHA256])
    run('compile', ['/usr/bin/cmake','--build',str(cmake),'--parallel','2'])
    run('CTest', ['/usr/bin/ctest','--test-dir',str(cmake),'--output-on-failure',
                  '--output-junit',str(output/'private-tests.xml')])
    count = tests(output/'private-tests.xml')
    compiled = commands(cmake/'compile_commands.json')
    found = list((cmake/'CMakeFiles/hc_down_panel_pair.dir').rglob('hc-down-panel-pair-probe.hip.o'))
    if len(found) != 1:
        raise ValueError('Missing exact two-kernel private HC object')
    target = output/'panel-pair.o'
    shutil.copyfile(found[0], target)
    run('static-audit', [sys.executable,'-B',str(root/'tools/qualification/hc-down-panel-pair-audit.py'),
        '--object',str(target),'--reference',str(root/'inputs/native.hsaco'),
        '--reference-sha256',NATIVE_IMAGE_SHA256,'--function-sha256',NATIVE_FUNCTION_SHA256,
        '--readelf','/opt/rocm/llvm/bin/llvm-readelf','--objdump','/opt/rocm/llvm/bin/llvm-objdump',
        '--output',str(output/'numerical-images')], 300)
    audit = read(output/'numerical-images/audit.json')
    assert audit['passed'] and audit['native_function_metadata_descriptor_exact']
    inputs(root)
    receipt = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        actual_HIP_translation_units=1, private_control_and_candidate_functions_compiled=2,
        selected_model_compilations=0, actual_CTests=count,
        source_manifest_sha256=sha(root/'source-inputs.json'), contract=contract,
        actual_compile_commands=compiled, journal=journal, static_audit=audit,
        client_linked=False, numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False)
    (output/'build-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(passed=True, actual_CTests=count, actual_HIP_translation_units=1,
                         GPU_used=False, model_inference=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    build(parser.parse_args().root)
