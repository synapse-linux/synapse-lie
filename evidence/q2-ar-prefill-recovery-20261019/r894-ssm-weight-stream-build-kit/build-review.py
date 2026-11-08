# SPDX-License-Identifier: MIT
"""Independent review of an actual masked SSM build; never runs its client.

Run inside the separately admitted keeper. Source inventory and case result
belong to that frozen staging directory, not a synthetic CPU method fixture.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

JOURNAL = ('configure', 'compile', 'CTest', 'original-oracle-controls',
           'static-audit', 'configure-client', 'link-client')
COUNTS = {'actual_private_numerical_HIP_compilations': 2,
          'actual_fixture_HIP_frontend_compilations': 2,
          'selected_native_compilations': 0, 'actual_CTests': 4,
          'original_oracle_controls_exit_code': 0}
TRUE_FLAGS = ('passed', 'GPU_masked', 'client_linked')
FALSE_FLAGS = ('GPU_used', 'model_inference', 'numerical_GPU_qualified',
               'performance_measured', 'normal_default_changed',
               'client_executed', 'sentinel_linked', 'future_grant')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt_contract(receipt, case, journal):
    """Validate metadata only; this alone never proves a compiled artifact."""
    require(all(receipt.get(k) is True for k in TRUE_FLAGS), 'Incomplete masked SSM build status')
    require(all(receipt.get(k) is False for k in FALSE_FLAGS), 'Unexpected GPU/default/future claim')
    require(all(type(receipt.get(k)) is int and receipt[k] == n for k, n in COUNTS.items()),
            'Wrong actual SSM compilation/test census')
    require(type(case.get('actual_exit_code')) is int and case['actual_exit_code'] == 0 and
            case.get('timed_out') is False and case.get('GPU_masked') is True and
            case.get('model_inference') is False and case.get('future_grant') is False,
            'Actual masked SSM build case failed or is incomplete')
    require(isinstance(journal, list) and len(journal) == len(JOURNAL) and
            tuple(row.get('name') for row in journal) == JOURNAL, 'Incomplete SSM command journal')
    require(receipt.get('journal') == journal, 'Receipt and actual journal differ')
    for row in journal:
        require(type(row.get('actual_exit_code')) is int and row['actual_exit_code'] == 0 and
                row.get('timed_out') is False, 'SSM command failed or timed out')
        require(isinstance(row.get('argv'), list) and len(row['argv']) >= 2 and
                all(isinstance(arg, str) and arg for arg in row['argv']), 'Missing actual SSM argv')


def inventory(root, rows):
    require(isinstance(rows, dict) and 0 < len(rows) <= 20000, 'Missing staged source inventory')
    for name, pin in rows.items():
        require(isinstance(name, str), 'Non-string source path')
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts and str(relative) == name and
                isinstance(pin, dict) and set(pin) == {'bytes', 'sha256'} and
                type(pin['bytes']) is int and 0 <= pin['bytes'] <= 64 * 1024**2 and
                isinstance(pin['sha256'], str) and len(pin['sha256']) == 64 and
                all(c in '0123456789abcdef' for c in pin['sha256']), 'Invalid staged source member')
        path = root / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root) and
                path.stat().st_size == pin['bytes'] and relative.suffix not in ('.gguf', '.safetensors'),
                'Staged source/code artifact path or size differs: ' + name)
        artifacts = {'inputs/native.o': b'\x7fELF', 'inputs/native.hsaco': b'\x7fELF',
                     'inputs/native.a': b'!<arch>\n', 'inputs/matrix.a': b'!<arch>\n'}
        if name in artifacts:
            with path.open('rb') as stream:
                require(stream.read(len(artifacts[name])) == artifacts[name], 'Code artifact magic differs')
        else:
            require(pin['bytes'] <= 4 * 1024**2 and relative.suffix not in ('.a', '.o', '.hsaco'),
                    'Unexpected code/source payload: ' + name)
        require(sha(path) == pin['sha256'],
                'Staged source/code artifact changed: ' + name)


def command_routes(journal, root, out):
    """Bind executed commands to the actual private build and fixture trees."""
    private, client, q = out / 'private', out / 'client', root / 'tools/qualification'
    argv = {row['name']: row['argv'] for row in journal}
    options = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
               '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
               '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
               '-DPython3_EXECUTABLE=/usr/bin/python3']
    require(argv['configure'] == ['/usr/bin/cmake', '-S', str(q / 'ssm_weight_stream_build'),
                                  '-B', str(private), *options], 'Wrong private SSM configure command')
    for name, directory in [('compile', private), ('link-client', client)]:
        require(argv[name] == ['/usr/bin/cmake', '--build', str(directory), '--parallel', '2'],
                'Wrong SSM compile/link command: ' + name)
    require(argv['CTest'] == ['/usr/bin/ctest', '--test-dir', str(private), '--output-on-failure',
                             '--output-junit', str(out / 'private-tests.xml')], 'Wrong original CTest command')
    require(argv['original-oracle-controls'][1:] == ['-B', str(q / 'test-ssm-reviewer-dispatch.py')],
            'Wrong original numerical-oracle checker')
    require(argv['static-audit'][1:] == ['-B', str(q / 'ssm-weight-stream-audit.py'),
        '--native-object', str(root / 'inputs/native.o'), '--sentinel-object', str(out / 'sentinel.o'),
        '--candidate-object', str(out / 'candidate.o'), '--contract', str(root / 'input-contract.json'),
        '--output', str(out / 'numerical-images')], 'Wrong full-module SSM intake command')
    expected = ['/usr/bin/cmake', '-S', str(q / 'ssm_weight_stream_component'), '-B', str(client), *options]
    require(argv['configure-client'][:len(expected)] == expected and
            all(arg.startswith('-DLIE_SSM_') for arg in argv['configure-client'][len(expected):]),
            'Wrong SSM fixture configure command')


def link_bindings(argv, cache_text, root, out, contract, audit, digest):
    expected = {'LIE_SSM_OBJECT': str(out / 'candidate.o'),
        'LIE_SSM_OBJECT_SHA256': audit['roles']['candidate']['object_sha256'],
        'LIE_SSM_INTAKE_FILE': str(out / 'numerical-images/ISA-audit.json'),
        'LIE_SSM_INTAKE_SHA256': digest}
    for role in ('native', 'matrix'):
        expected['LIE_SSM_' + role.upper() + '_ARCHIVE'] = str(root / ('inputs/' + role + '.a'))
        expected['LIE_SSM_' + role.upper() + '_ARCHIVE_SHA256'] = contract[role + '_archive_sha256']
    for key, arm, part in [('NATIVE', 'native', 'projection'), ('CANDIDATE', 'candidate', 'projection'),
                           ('BOUNDARY', 'native', 'boundary'), ('CANDIDATE_BOUNDARY', 'candidate', 'boundary')]:
        expected['LIE_SSM_' + key + '_SYMBOL'] = audit['roles'][arm]['kernels'][part]['full_metadata']['.name']
    bindings = [arg[2:].split('=', 1) for arg in argv if arg.startswith('-DLIE_SSM_')]
    require(len(bindings) == len(expected) and len(dict(bindings)) == len(expected) and
            dict(bindings) == expected, 'Actual SSM link inputs differ or are duplicated')
    cache = {}
    for line in cache_text.splitlines():
        if not line or line.startswith(('#', '//')) or ':' not in line or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.split(':', 1)[0]
        if key in expected:
            require(key not in cache, 'Duplicate SSM CMake cache binding')
            cache[key] = value
    require(cache == expected, 'Generated CMake cache does not bind the audited SSM inputs')
    return expected


def review(root, manifest_path, case_path, output):
    require(all(os.environ.get(k) == '-1' for k in
                ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')),
            'Independent build review requires masked GPU visibility')
    root, output = Path(root).resolve(), Path(output).resolve()
    inventory(root, read(manifest_path))
    q, out = root / 'tools/qualification', root / 'build'
    spec = importlib.util.spec_from_file_location('actual_ssm_weight_build', q / 'ssm-weight-stream-build.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    contract = builder.inputs(root)
    receipt, case, journal = read(out / 'build-receipt.json'), read(case_path), read(out / 'commands.json')
    receipt_contract(receipt, case, journal)
    require(isinstance(case.get('argv'), list) and len(case['argv']) == 2 and
            isinstance(case['argv'][0], str) and bool(case['argv'][0]) and
            case['argv'][1] == str(root / 'build-ssm.py'), 'Wrong masked SSM build entry')
    command_routes(journal, root, out)
    require(receipt['contract'] == contract and receipt['source_manifest_sha256'] == sha(root / 'source-inputs.json'),
            'Build receipt does not bind the original SSM inputs')
    require(builder.common.tests(out / 'private-tests.xml') == receipt['actual_CTests'], 'CTest replay differs')
    require(builder.commands(out / 'private/compile_commands.json', root) == receipt['actual_compile_commands'],
            'Actual numerical/host compile commands differ')
    require(builder.commands(out / 'client/compile_commands.json', root, client=True) == receipt['client_compile_commands'],
            'Actual fixture compile commands differ')
    audit = read(out / 'numerical-images/ISA-audit.json')
    require(audit == receipt['static_audit'] and audit['passed'] is True, 'Original static intake differs')
    for role, target in [('candidate', 'ssm_weight_stream.dir'), ('sentinel', 'ssm_weight_stream_sentinel.dir')]:
        objects = [p for p in (out / 'private').rglob('ssm-weight-stream-probe.hip.o') if target in p.parts]
        require(len(objects) == 1 and not objects[0].is_symlink() and
                sha(objects[0]) == sha(out / (role + '.o')) == audit['roles'][role]['object_sha256'],
                'Audited SSM object does not match its actual compile output: ' + role)
    link = next(row['argv'] for row in journal if row['name'] == 'configure-client')
    link_bindings(link, (out / 'client/CMakeCache.txt').read_text(), root, out, contract, audit,
                  sha(out / 'numerical-images/ISA-audit.json'))
    binary = out / 'client/lie-ssm-weight-stream-qualify'
    require(binary.is_file() and not binary.is_symlink() and sha(binary) == receipt['client_sha256'],
            'Complete linked SSM fixture differs')
    output.mkdir(exist_ok=False)
    args = [sys.executable, '-B', str(q / 'ssm-weight-stream-audit.py'),
        '--native-object', str(root / 'inputs/native.o'), '--sentinel-object', str(out / 'sentinel.o'),
        '--candidate-object', str(out / 'candidate.o'), '--contract', str(root / 'input-contract.json'),
        '--output', str(output / 'numerical-images')]
    builder.run_command(output, [], 'full-static-replay', args, 300)
    replay = read(output / 'numerical-images/ISA-audit.json')
    require(replay == audit, 'Independent full-module WGP/cache-policy intake differs')
    images = builder.client_images(binary, replay, output / 'client-images')
    require(images == receipt['client_images'], 'Independent linked-image inventory differs')
    inventory(root, read(manifest_path))
    result = dict(passed=True, independent_static_audit_identical=True,
        independent_linked_images_identical=True, client_sha256=sha(binary),
        build_receipt_sha256=sha(out / 'build-receipt.json'), source_inventory_sha256=sha(manifest_path),
        actual_private_numerical_HIP_compilations=2, actual_fixture_HIP_frontend_compilations=2,
        actual_CTests=4, client_linked=True, client_executed=False, GPU_used=False,
        numerical_GPU_qualified=False, performance_measured=False, normal_default_changed=False,
        future_grant=False)
    (output / 'review.json').write_text(json.dumps(result, indent=2) + '\n')
    return result



if __name__ == '__main__':
    import traceback
    stage = Path(sys.argv[1])
    try:
        result = review(stage / 'workspace', stage / 'workspace-inputs.json',
                        stage / 'build-case-result.json', stage / 'independent-build-review')
        code = 0
    except BaseException as error:
        result = dict(passed=False, error=repr(error), traceback=traceback.format_exc(),
            GPU_used=False, model_inference=False, future_grant=False)
        code = 1
    result['plan_sha256'] = sha(stage / 'plan.json')
    (stage / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    raise SystemExit(code)
