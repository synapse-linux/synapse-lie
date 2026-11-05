# SPDX-License-Identifier: MIT
"""One masked HC compile; exact native control, ten executed CTests, full ELF audit."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
contract = read(W / 'input-contract.json')
for name, digest in contract['input_sha256'].items():
    assert sha(W / name) == digest, name
commands = []


def run(name, argv, timeout=600):
    with (W / (name + '.stdout')).open('xb') as out, (W / (name + '.stderr')).open('xb') as err:
        child = subprocess.run(argv, cwd=W, stdout=out, stderr=err, timeout=timeout)
    commands.append(dict(name=name, argv=argv, actual_exit_code=child.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)


def configure(source, build):
    return ['/usr/bin/cmake', '-S', str(W / source), '-B', str(build), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
            '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
            '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
            '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DPython3_EXECUTABLE=/usr/bin/python3']


def tests(build, names, stem):
    run(stem, ['/usr/bin/ctest', '--test-dir', str(build), '--output-on-failure',
               '--output-junit', str(W / (stem + '.xml'))])
    rows = ET.parse(W / (stem + '.xml')).getroot().findall('testcase')
    assert len(rows) == len(names) and {r.attrib['name'] for r in rows} == set(names)
    assert all(r.get('status', 'run') == 'run' and not any(
        r.find(t) is not None for t in ('failure', 'error', 'skipped')) for r in rows)
    return len(rows)


numerical = W / 'numerical-build'
reference = W / contract['reference_record']['path']
args = configure('tools/qualification/hc_down_unroll4', numerical)
args += ['-DLIE_HCD_REFERENCE_RECORD=' + str(reference),
         '-DLIE_HCD_REFERENCE_RECORD_SHA256=' + sha(reference)]
run('numerical-configure', args)
run('numerical-build', ['/usr/bin/cmake', '--build', str(numerical), '--parallel', '2'])
n = tests(numerical, {'hc-down-unroll4-entry-normal', 'hc-down-unroll4-entry-sanitized',
                     'hc-down-unroll4-composition', 'hc-down-unroll4-audit-controls'}, 'numerical-CTest')
compiled = read(numerical / 'compile_commands.json')
hip = [r for r in compiled if Path(r['file']).suffix == '.hip']
assert len(hip) == 1 and Path(hip[0]['file']).name == 'hc-down-unroll4-probe.hip'
flags = shlex.split(hip[0]['command']) if 'command' in hip[0] else hip[0]['arguments']
assert {'-O3', '-ffast-math', '-fno-finite-math-only'}.issubset(flags)
assert '-mcumode' not in flags
assert {Path(r['file']).name for r in compiled} == {
    'hc-down-unroll4-probe.hip', 'test-hc-down-unroll4-entry.cpp',
    'qwen_hc.c', 'qwen_hc_state.c', 'qwen_token_ops.c'}
objects = list(numerical.rglob('hc-down-unroll4-probe.hip.o'))
assert len(objects) == 1
shutil.copyfile(objects[0], W / 'candidate.o')
archive = W / contract['native_archive']['path']
with (W / 'fallback.o').open('xb') as out:
    subprocess.run(['/usr/bin/ar', 'p', str(archive), 'hc_down_f16.hip.o'], stdout=out, check=True)
assert sha(W / 'fallback.o') == contract['fallback_object_sha256']
sys.path.insert(0, str(W / 'tools/qualification'))
spec = importlib.util.spec_from_file_location('hc_unroll_build_audit',
    W / 'tools/qualification/hc-down-unroll4-audit.py')
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)
audit = auditor.audit(W / 'candidate.o', W / contract['reference_image']['path'],
    contract['reference_image']['sha256'], contract['native_function_sha256'],
    W / 'numerical-images', '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
shutil.copyfile(audit['image']['path'], W / 'expected-hc-pair.hsaco')
client = W / 'client-build'
args = configure('tools/qualification/hc_down_unroll4_component', client)
for role, path in [('NUMERICAL', W / 'candidate.o'), ('FALLBACK', W / 'fallback.o')]:
    args += ['-DLIE_' + role + '_OBJECT=' + str(path), '-DLIE_' + role + '_SHA256=' + sha(path)]
run('qualifier-configure', args)
run('qualifier-build', ['/usr/bin/cmake', '--build', str(client), '--parallel', '2'])
n += tests(client, {'hc-down-unroll4-graph-normal', 'hc-down-unroll4-graph-sanitized',
    'hc-down-unroll4-origin-normal', 'hc-down-unroll4-origin-sanitized',
    'hc-down-unroll4-fixture-composition', 'hc-down-unroll4-real-reader'}, 'qualifier-CTest')
assert sha(archive) == contract['native_archive']['sha256']
from hip_codeobjects import verify_expected_codeobjects
roles = {role: dict(path=str(W / 'expected-hc-pair.hsaco'), symbol=audit['function_symbols'][role],
    function_sha256=audit['resources'][role]['ISA']['code_sha256']) for role in ('parent', 'candidate')}
binary = client / 'lie-hc-down-unroll4-qualify'
images = verify_expected_codeobjects(binary, W / 'linked-images', roles)
info = subprocess.run([str(binary), '--build-info'], cwd=W, capture_output=True, timeout=20)
(W / 'masked-build-info.stdout').write_bytes(info.stdout)
(W / 'masked-build-info.stderr').write_bytes(info.stderr)
assert info.returncode == 0
build_info = json.loads(info.stdout)
assert build_info['synthetic'] is True and build_info['model_inference'] is False
assert build_info == dict(synthetic=True, model_inference=False, target='gfx1151',
    operator='hc-down-k16-unroll4', private_rows=2048, parent_kernels=1,
    candidate_kernels=1, performance_assessed=False)
receipt = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
    performance_measured=False, numerical_GPU_qualified=False, actual_CTests=n,
    numerical_translation_units_compiled=1, native_control_copy_recompiled=True,
    native_control_full_function_exact=True, original_native_archive_changed=False,
    commands=commands, contract=contract, static_audit=audit, exact_linked_images=images,
    binary=dict(path='client-build/lie-hc-down-unroll4-qualify', bytes=binary.stat().st_size,
        sha256=sha(binary), build_info=build_info), normal_default_changed=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=n, GPU_used=False,
                     native_control_copy_recompiled_and_verified_exact=True)))
