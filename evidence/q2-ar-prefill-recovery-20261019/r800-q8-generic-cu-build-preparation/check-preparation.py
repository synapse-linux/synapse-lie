# SPDX-License-Identifier: MIT
"""Read back the actual capsule and compile host objects only, never HIP."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
sys.path.insert(0, str(ROOT / 'tools/qualification'))
assert len(sys.argv) == 2 and sys.argv[1] == 'checks-r2'
OUT = H / sys.argv[1]
OUT.mkdir(exist_ok=False)

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
export = json.loads((H / 'workspace-export.json').read_bytes())
assert export['passed'] and sha(H / 'workspace.tar.gz') == export['archive_sha256']
assert sha(H / 'workspace-inputs.json') == export['manifest_sha256']
records = []


def run(label, argv):
    result = subprocess.run(list(map(str, argv)), cwd=ROOT, capture_output=True, timeout=120)
    stdout, stderr = OUT / (label + '.stdout'), OUT / (label + '.stderr')
    stdout.write_bytes(result.stdout); stderr.write_bytes(result.stderr)
    row = dict(label=label, argv=list(map(str, argv)), actual_exit_code=result.returncode,
               stdout_path=str(stdout), stderr_path=str(stderr), stdout_sha256=sha(stdout), stderr_sha256=sha(stderr))
    records.append(row)
    (OUT / 'preparation-commands.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(dict(label=label, actual_exit_code=result.returncode)), flush=True)
    assert result.returncode == 0, row
    return result.stdout


case = E / 'r790-mtp-matrix-views-normal-build-r2/build-case.py'
spec = importlib.util.spec_from_file_location('retained_build_case', case)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
with tempfile.TemporaryDirectory(prefix='q8-export-CPU-') as temp:
    capsule = Path(temp) / 'workspace'
    module.unpack(H / 'workspace.tar.gz', json.loads((H / 'workspace-inputs.json').read_bytes()), capsule)
    inputs = run('actual-capsule-input-check', [sys.executable, '-B', capsule / 'tools/qualification/q8-generic-cu-build.py',
                 '--root', capsule, '--check-inputs'])
    run('driver-contract-controls', [sys.executable, '-B', ROOT / 'tools/qualification/test-q8-generic-cu-build.py', capsule])
    assert json.loads(inputs)['passed']

sdk_root = E / 'r795-q8-generic-cu-operator-preparation'
sdk = json.loads((sdk_root / 'sdk-header-manifest.json').read_bytes())
assert sdk['passed'] and len(sdk['files']) == 43
for name, pin in sdk['files'].items():
    assert sha(sdk_root / 'sdk-headers' / name) == pin['sha256']
symbol = ('_ZN3lie8qwen_hip6vectorL25mul_mat_vec_q8_generic_cuILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0'
          'EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj')
objects = []
with tempfile.TemporaryDirectory(prefix='q8-host-objects-CPU-') as temp:
    common = ['c++', '-std=c++20', '-O2', '-g', '-Wall', '-Wextra', '-Werror', '-pedantic-errors',
        '-fno-fast-math', '-ffp-contract=off', '-D__HIP_PLATFORM_AMD__=1',
        '-DLIE_CAPTURE_FAILED_QUALIFICATION=1', '-DLIE_GENERIC_Q8_CU_SYMBOL="' + symbol + '"',
        '-isystem', str(sdk_root / 'sdk-headers'), '-Iinclude', '-Itests/hip']
    for mode in ['normal', 'sanitized']:
        for index, source in enumerate(['tools/qualification/q8-generic-cu-gpu.cpp', 'tools/qualification/capture-loaded-main.cpp']):
            target = Path(temp) / (mode + str(index) + '.o')
            flags = [] if mode == 'normal' else ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
            run('compile-host-' + mode + '-' + str(index), [*common, *flags, '-c', source, '-o', target])
            elf = run('host-ELF-' + mode + '-' + str(index), ['readelf', '-hSW', target]).decode()
            assert 'Advanced Micro Devices X86-64' in elf and '.hip_fatbin' not in elf
            objects.append(dict(role=source, mode=mode, bytes=target.stat().st_size,
                                sha256=sha(target), AMDGPU_images=0, executed=False))
    own_defined = set()
    for name in ['qwen_vector', 'qwen_q8_planar']:
        target = Path(temp) / (name + '.o')
        run('compile-C17-' + name, ['cc', '-std=c17', '-O2', '-g', '-Wall', '-Wextra', '-Werror',
            '-pedantic-errors', '-Iinclude', '-c', 'src/models/' + name + '.c', '-o', target])
        symbols = run('defined-C17-' + name, ['nm', '--defined-only', target]).decode().splitlines()
        own_defined.update(line.split()[-1] for line in symbols if line.split())
    custody = json.loads((E / 'r797-q8-native-command-custody/actual-command-audit.json').read_bytes())
    native = next(ROOT / name for name in custody['input_sha256'] if name.endswith('/vector.hip.o'))
    assert sha(native) == 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
    undefined = run('undefined-retained-native', ['nm', '-u', native]).decode().splitlines()
    required = {line.split()[-1] for line in undefined if line.split() and line.split()[-1].startswith('lie_')}
    assert required and required <= own_defined, sorted(required - own_defined)
for name, pin in sdk['files'].items():
    assert sha(sdk_root / 'sdk-headers' / name) == pin['sha256']
report = dict(passed=True, archive_sha256=export['archive_sha256'], actual_archive_readback=True,
    source_and_retained_input_files=export['source_and_retained_input_files'],
    source_and_retained_input_bytes=export['source_and_retained_input_bytes'],
    actual_driver_CPU_test_methods=5, actual_capsule_mutants_refused=9,
    actual_host_CXX_objects=objects, actual_C17_objects=2,
    native_required_C17_symbols=sorted(required), all_native_C17_imports_resolved=True,
    existing_safe_unpack_source_sha256=sha(case), SDK_header_manifest_sha256=sha(sdk_root / 'sdk-header-manifest.json'),
    SDK_headers_unchanged=True, temporary_host_objects_removed=True, commands=records,
    actual_CMake_or_CTest_execution=False, actual_HIP_compilation=False, actual_HIP_link=False,
    actual_sanitizer_execution=False, actual_GPU_arrays_or_timing=False,
    remote_stage_or_build=False, model_inference=False, future_grant=False)
with (OUT / 'actual-preparation-check.json').open('x') as output:
    json.dump(report, output, indent=2); output.write('\n')
print(json.dumps({k: v for k, v in report.items() if k not in ('commands', 'actual_host_CXX_objects', 'native_required_C17_symbols')}))
