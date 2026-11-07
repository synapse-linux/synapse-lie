# SPDX-License-Identifier: MIT
"""Masked SSM candidate/control build and complete fixture link, never GPU run.

Invoke only inside a separately admitted owned build keeper. This tool neither
stages nor acquires ownership. Its compiled fixture needs a later GPU scope.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
from hip_codeobjects import extract_codeobjects

spec = importlib.util.spec_from_file_location('retained_ssm_build_checks', Q / 'ssm-epilogue-vector-build.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
TESTS = {'ssm-weight-stream-entry-normal', 'ssm-weight-stream-entry-sanitized',
         'ssm-weight-stream-qualification-controls', 'ssm-weight-stream-audit-controls'}
common.TESTS = TESTS
sha = common.sha
read = common.read


def inputs(root):
    root = Path(root).resolve()
    manifest = read(root / 'source-inputs.json')
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('Missing frozen SSM source/control manifest')
    artifacts = {'inputs/native.o': b'\x7fELF', 'inputs/native.hsaco': b'\x7fELF',
                 'inputs/native.a': b'!<arch>\n', 'inputs/matrix.a': b'!<arch>\n'}
    for name, pin in manifest.items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or str(relative) != name or
            not isinstance(pin, dict) or set(pin) != {'bytes', 'sha256'} or
            type(pin['bytes']) is not int or pin['bytes'] < 0 or
            not isinstance(pin['sha256'], str) or len(pin['sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in pin['sha256'])):
            raise ValueError('Invalid frozen SSM input identity')
        path = root / relative
        if (path.is_symlink() or not path.resolve().is_relative_to(root) or
            not path.is_file() or path.stat().st_size != pin['bytes'] or
            relative.suffix in ('.gguf', '.safetensors')):
            raise ValueError('Frozen SSM input path/size differs: ' + name)
        if name in artifacts:
            with path.open('rb') as stream:
                if stream.read(len(artifacts[name])) != artifacts[name]:
                    raise ValueError('Expected code artifact, not model payload: ' + name)
        elif pin['bytes'] > 4 * 1024 * 1024 or relative.suffix in ('.a', '.o', '.hsaco'):
            raise ValueError('Unspecified or oversized SSM source artifact: ' + name)
    if not artifacts.keys() <= manifest.keys():
        raise ValueError('Missing imported SSM code artifacts')
    # Reuse the retained source-byte and native-object/image identity checks.
    contract = common.inputs(root)
    if contract.get('schema') != 'lie.ssm-weight-stream-build-input.v1':
        raise ValueError('Wrong SSM weight-policy build schema')
    for field in ('native_function_sha256', 'native_symbols'):
        values = contract.get(field)
        if not isinstance(values, dict) or set(values) != {'projection', 'boundary'}:
            raise ValueError('Incomplete selected SSM function identity')
        pattern = r'[0-9a-f]{64}' if field.endswith('sha256') else r'_Z[A-Za-z0-9_]+'
        if any(not isinstance(v, str) or not re.fullmatch(pattern, v) for v in values.values()):
            raise ValueError('Invalid selected SSM function identity')
    for role in ('native', 'matrix'):
        if sha(root / ('inputs/' + role + '.a')) != contract[role + '_archive_sha256']:
            raise ValueError('Wrong imported SSM numerical archive: ' + role)
    return contract


def commands(path, root, *, client=False):
    path, root = Path(path).resolve(), Path(root).resolve()
    rows = read(path)
    if not isinstance(rows, list) or len(rows) != (2 if client else 8):
        raise ValueError('Unexpected actual SSM compile-unit count')
    census = {}
    roles = set()
    host_modes = set()
    for row in rows:
        source = Path(row['file']).resolve()
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        standard = '-std=c17' if source.suffix == '.c' else '-std=c++20'
        if standard not in argv or argv.count('-o') != 1:
            raise ValueError('Missing actual C17/C++20 standard or output role')
        output = argv[argv.index('-o') + 1]
        if client:
            expected = {path.parent / 'ssm-weight-stream-gpu.cpp',
                        root / 'tools/qualification/capture-loaded-main.cpp'}
            if (source not in expected or '-fno-fast-math' not in argv or
                '-ffp-contract=off' not in argv or '-ffast-math' in argv or
                '--offload-arch=gfx1151' not in argv or
                not any(argv[i:i+2] == ['-x', 'hip'] for i in range(len(argv)-1))):
                raise ValueError('Unexpected SSM fixture/oracle compilation')
        elif source.suffix == '.hip':
            if (source != root / 'tools/qualification/ssm-weight-stream-probe.hip' or
                '--offload-arch=gfx1151' not in argv or '-mcumode' in argv or
                any(flag not in argv for flag in
                    ['-mno-cumode', '-O3', '-ffast-math', '-fno-finite-math-only'])):
                raise ValueError('Private SSM numerical source/target/math flags differ')
            role = ('sentinel' if 'ssm_weight_stream_sentinel.dir' in Path(output).parts else
                    'candidate' if 'ssm_weight_stream.dir' in Path(output).parts else None)
            if role is None or role in roles:
                raise ValueError('Duplicate or missing private SSM numerical role')
            roles.add(role)
        else:
            expected = {root / 'src/models/qwen_f16_projection.c',
                        root / 'src/models/qwen_ssm_component.c',
                        path.parent / 'candidate/generated/test-entry.cpp'}
            sanitized = 'ssm-weight-stream-entry-sanitized.dir' in Path(output).parts
            normal = 'ssm-weight-stream-entry-normal.dir' in Path(output).parts
            if (source not in expected or '-UNDEBUG' not in argv or sanitized == normal or
                sanitized != ('-fsanitize=address,undefined' in argv) or
                sanitized and any(flag not in argv for flag in ['-fno-omit-frame-pointer', '-fno-pie'])):
                raise ValueError('Unexpected SSM host recorder/assertion/sanitizer compilation')
            key = (source.name, 'sanitized' if sanitized else 'normal')
            if key in host_modes:
                raise ValueError('Duplicate SSM host source/mode compilation')
            host_modes.add(key)
        census[source.name] = census.get(source.name, 0) + 1
    expected = ({'ssm-weight-stream-gpu.cpp': 1, 'capture-loaded-main.cpp': 1} if client else
                {'ssm-weight-stream-probe.hip': 2, 'test-entry.cpp': 2,
                 'qwen_f16_projection.c': 2, 'qwen_ssm_component.c': 2})
    if census != expected or (not client and roles != {'candidate', 'sentinel'}):
        raise ValueError('Actual SSM compile source/role census differs')
    if not client and host_modes != {(name, mode) for name in
            ('test-entry.cpp', 'qwen_f16_projection.c', 'qwen_ssm_component.c')
            for mode in ('normal', 'sanitized')}:
        raise ValueError('Missing normal or sanitized SSM source compilation')
    return rows


def run_command(out, journal, name, argv, timeout=1200):
    code, timed_out = None, False
    with (out / (name + '.stdout')).open('xb') as stdout, (out / (name + '.stderr')).open('xb') as stderr:
        try:
            code = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    journal.append(dict(name=name, argv=argv, actual_exit_code=code, timed_out=timed_out))
    (out / 'commands.json').write_text(json.dumps(journal, indent=2) + '\n')
    if timed_out or code:
        raise SystemExit(124 if timed_out else code)


def client_images(binary, audit, output):
    images = extract_codeobjects(binary, output)
    hashes = [sha(path) for path in images]
    for role in ('native', 'candidate'):
        if hashes.count(audit['roles'][role]['image_sha256']) != 1:
            raise ValueError('Linked SSM target image is absent or duplicated: ' + role)
    if audit['roles']['sentinel']['image_sha256'] in hashes:
        raise ValueError('Unlinked SSM extraction control entered the client')
    return dict(all_embedded_image_sha256=hashes, exact_target_images_present=True,
                sentinel_absent=True, actual_loaded_images_verified=False)


def build(root):
    root = Path(root).resolve()
    if not all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')):
        raise ValueError('GPU visibility must be masked')
    contract = inputs(root)
    out = root / 'build'
    out.mkdir(exist_ok=False)
    journal = []
    def run(name, argv, timeout=1200):
        run_command(out, journal, name, [str(x) for x in argv], timeout)
    options = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3']
    private = out / 'private'
    run('configure', ['/usr/bin/cmake', '-S', root / 'tools/qualification/ssm_weight_stream_build',
                       '-B', private, *options])
    run('compile', ['/usr/bin/cmake', '--build', private, '--parallel', '2'])
    run('CTest', ['/usr/bin/ctest', '--test-dir', private, '--output-on-failure',
                  '--output-junit', out / 'private-tests.xml'])
    n = common.tests(out / 'private-tests.xml')
    compiled = commands(private / 'compile_commands.json', root)
    run('original-oracle-controls', [sys.executable, '-B',
        root / 'tools/qualification/test-ssm-reviewer-dispatch.py'], 180)
    objects = {}
    for role, target in [('candidate', 'ssm_weight_stream.dir'),
                         ('sentinel', 'ssm_weight_stream_sentinel.dir')]:
        found = [p for p in private.rglob('ssm-weight-stream-probe.hip.o') if target in p.parts]
        if len(found) != 1 or found[0].is_symlink():
            raise ValueError('Missing exact private SSM object: ' + role)
        objects[role] = out / (role + '.o')
        shutil.copyfile(found[0], objects[role])
    run('static-audit', [sys.executable, '-B', root / 'tools/qualification/ssm-weight-stream-audit.py',
        '--native-object', root / 'inputs/native.o', '--sentinel-object', objects['sentinel'],
        '--candidate-object', objects['candidate'], '--contract', root / 'input-contract.json',
        '--output', out / 'numerical-images'], 300)
    intake = out / 'numerical-images/ISA-audit.json'
    audit = read(intake)
    if audit['passed'] is not True or audit['numerical_GPU_qualified'] is not False:
        raise ValueError('Invalid static SSM intake status')
    link = [f'-DLIE_SSM_OBJECT={objects["candidate"]}',
            f'-DLIE_SSM_OBJECT_SHA256={sha(objects["candidate"])}',
            f'-DLIE_SSM_INTAKE_FILE={intake}', f'-DLIE_SSM_INTAKE_SHA256={sha(intake)}']
    for role in ('native', 'matrix'):
        link += [f'-DLIE_SSM_{role.upper()}_ARCHIVE={root}/inputs/{role}.a',
                 f'-DLIE_SSM_{role.upper()}_ARCHIVE_SHA256={contract[role+"_archive_sha256"]}']
    for key, arm, part in [('NATIVE', 'native', 'projection'), ('CANDIDATE', 'candidate', 'projection'),
                           ('BOUNDARY', 'native', 'boundary'), ('CANDIDATE_BOUNDARY', 'candidate', 'boundary')]:
        link.append(f'-DLIE_SSM_{key}_SYMBOL={audit["roles"][arm]["kernels"][part]["full_metadata"][".name"]}')
    client = out / 'client'
    run('configure-client', ['/usr/bin/cmake', '-S', root / 'tools/qualification/ssm_weight_stream_component',
        '-B', client, *options, *link])
    run('link-client', ['/usr/bin/cmake', '--build', client, '--parallel', '2'])
    client_commands = commands(client / 'compile_commands.json', root, client=True)
    binary = client / 'lie-ssm-weight-stream-qualify'
    images = client_images(binary, audit, out / 'client-images')
    inputs(root)
    result = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
        actual_private_numerical_HIP_compilations=2, actual_fixture_HIP_frontend_compilations=2,
        selected_native_compilations=0, actual_CTests=n, original_oracle_controls_exit_code=0,
        numerical_GPU_qualified=False, performance_measured=False, normal_default_changed=False,
        journal=journal, source_manifest_sha256=sha(root / 'source-inputs.json'),
        contract=contract, actual_compile_commands=compiled, client_compile_commands=client_commands,
        static_audit=audit, client_sha256=sha(binary), client_images=images,
        client_linked=True, client_executed=False, sentinel_linked=False, future_grant=False)
    (out / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, client_linked=True, client_executed=False,
                         actual_CTests=n, numerical_GPU_qualified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    build(parser.parse_args().root)
