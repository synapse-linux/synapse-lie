# SPDX-License-Identifier: MIT
"""Actual local CPU/source qualification; no HIP compile, link or GPU API."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
Q = ROOT / 'tools/qualification'
records = []


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(label, argv):
    argv = [str(arg) for arg in argv]
    stdout, stderr = H / (label + '.stdout'), H / (label + '.stderr')
    record = dict(label=label, argv=argv, actual_exit_code=None,
                  stdout=str(stdout.relative_to(ROOT)), stderr=str(stderr.relative_to(ROOT)))
    try:
        child = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=60)
        stdout.write_bytes(child.stdout)
        stderr.write_bytes(child.stderr)
        record['actual_exit_code'] = child.returncode
    except (OSError, subprocess.TimeoutExpired) as error:
        record['observation_error'] = str(error)
        raise
    finally:
        records.append(record)
        (H / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
    assert child.returncode == 0, (label, child.stderr.decode(errors='replace'))
    return child.stdout


def main():
    assert not (H / 'preparation.json').exists(), 'Retain prior qualification before another batch'
    assert all(os.environ.get(key) == '-1' for key in
               ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert os.environ.get('ASAN_OPTIONS') == 'detect_leaks=1:abort_on_error=1'
    assert os.environ.get('UBSAN_OPTIONS') == 'halt_on_error=1'
    sources = [Q / name for name in ['q2-feature64-plan.h', 'q2-feature64-probe.h',
        'q2-feature64-probe.hip', 'q2-feature64-compose.py', 'test-q2-feature64-plan.c',
        'test-q2-feature64-compose.py', 'q2_feature64/CMakeLists.txt',
        'q2-code-address-compose.py', 'q2-wave-gpu.cpp', 'q2-probe-common.hpp',
        'q2-full-array-proof.hpp']]
    sources += [ROOT / name for name in ['src/models/qwen_routed.c',
        'include/lie/qwen_routed.h', 'kernels/hip/qwen_flash/routed.hpp']]
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    formatting = json.loads((H / 'oracle-formatting.json').read_bytes())
    assert formatting['only_whitespace_changed'] and formatting['all_nonwhitespace_bytes_exact']
    assert not formatting['thresholds_or_output_checks_changed']
    assert sha(ROOT / formatting['path']) == formatting['new_sha256']
    source_costs = E / 'r802-current-selected-prefill-reconciliation/analysis.json'
    costs = json.loads(source_costs.read_bytes())
    target, = [row for row in costs['kernels'] if 'RoutedQ2HalfStorageKernel<' in row['name']]
    assert target['calls'] == 48 * 128 and costs['current_numeric_control'] == 'R757'
    plan = json.loads((E / 'r785-attention-uniform-keys-normal-model256k/window-plan.json').read_bytes())
    binary = ROOT / plan['local_inputs']['qwen-control']
    native_record = E / 'r629-selected-kernel-costs/q2-current.json'
    native = json.loads(native_record.read_bytes())
    image = E / 'r784-attention-uniform-keys-normal-build-r3/local-audit-images-captured/co22.hsaco'
    assert sha(binary) == plan['control_binary_sha256']
    assert sha(image) == native['module_sha256']
    assert binary.read_bytes().count(image.read_bytes()) == 1
    run('composition-controls', [sys.executable, '-B', Q / 'test-q2-feature64-compose.py'])
    run('actual-composition', [sys.executable, '-B', Q / 'q2-feature64-compose.py',
        '--canonical', ROOT / 'kernels/hip/qwen_flash/routed.hpp',
        '--output', H / 'q2-feature64-generated.hpp', '--fixture', Q / 'q2-wave-gpu.cpp',
        '--fixture-output', H / 'q2-feature64-gpu.cpp'])
    units = []
    for mode in ('normal', 'sanitized'):
        output = H / ('plan-' + mode)
        flags = [] if mode == 'normal' else ['-fsanitize=address,undefined',
            '-fno-omit-frame-pointer', '-fno-pie', '-no-pie']
        run('compile-' + mode, ['cc', '-std=c17', '-O2', '-g', '-Wall', '-Wextra', '-Werror',
            '-pedantic-errors', '-UNDEBUG', '-Iinclude', '-Itools/qualification', *flags,
            Q / 'test-q2-feature64-plan.c', ROOT / 'src/models/qwen_routed.c', '-o', output])
        result = json.loads(run('run-' + mode, [output]))
        assert result['CPU_only'] and result['refusals'] == 29
        units.append(dict(mode=mode, result=result, executable_sha256=sha(output)))
    sdk_root = E / 'r795-q8-generic-cu-operator-preparation'
    sdk_manifest = sdk_root / 'sdk-header-manifest.json'
    sdk = json.loads(sdk_manifest.read_bytes())
    assert sdk['passed'] and len(sdk['files']) == 43
    for name, pin in sdk['files'].items():
        assert sha(sdk_root / 'sdk-headers' / name) == pin['sha256']
    extra_manifest = H / 'sdk-header-manifest.json'
    extra = json.loads(extra_manifest.read_bytes())
    assert extra['actual_exit_code'] == 0 and extra['read_only'] and not extra['new_GPU_work']
    assert len(extra['files']) == 3 and extra['expanded_bytes'] == 49369
    for name, pin in extra['files'].items():
        assert sha(H / 'sdk-headers' / name) == pin['sha256']
    # Quoted includes are relative to their header, not to the parallel SDK
    # search root. Materialize one immutable tree; retain exact prior bytes.
    for name, pin in sdk['files'].items():
        target_header = H / 'sdk-headers' / name
        target_header.parent.mkdir(parents=True, exist_ok=True)
        if not target_header.exists():
            os.link(sdk_root / 'sdk-headers' / name, target_header)
        assert sha(target_header) == pin['sha256']
    host_object = H / 'fixture-host-only.o'
    run('compile-host-fixture', ['c++', '-std=c++20', '-O2', '-g', '-Wall', '-Wextra',
        '-Werror', '-fno-fast-math', '-ffp-contract=off', '-D__HIP_PLATFORM_AMD__=1',
        '-DLIE_Q2_CANDIDATE_FEATURE64=1', '-DLIE_Q2_TIMING_CONDITIONED=1',
        '-include', 'chrono', '-include', 'array',
        '-isystem', H / 'sdk-headers',
        '-Iinclude', '-Itools/qualification',
        '-Itests/hip', '-c', H / 'q2-feature64-gpu.cpp', '-o', host_object])
    elf = run('inspect-host-fixture', ['readelf', '-hSW', host_object]).decode()
    assert 'Advanced Micro Devices X86-64' in elf and '.hip_fatbin' not in elf
    for name, digest in source_hashes.items():
        assert sha(ROOT / name) == digest
    for base, pins in [(sdk_root, sdk['files']), (H, extra['files'])]:
        for name, pin in pins.items():
            assert sha(base / 'sdk-headers' / name) == pin['sha256']
    result = dict(passed=True, source_sha256=sha(Path(__file__)), input_sha256=source_hashes,
        measured_current_prefill_source=dict(path=str(source_costs.relative_to(ROOT)),
            sha256=sha(source_costs), target=target),
        native_control=dict(binary_sha256=sha(binary), image_sha256=sha(image),
            exact_complete_image_occurrences=1, current_metadata_and_ISA_record=str(native_record.relative_to(ROOT)),
            metadata_and_ISA_record_sha256=sha(native_record), runtime_Q2_capture=False),
        actual_CPU_units=units, actual_composition_test_methods=3,
        actual_host_fixture_object=dict(bytes=host_object.stat().st_size,
            sha256=sha(host_object), AMDGPU_images=0, linked=False, executed=False),
        retained_SDK_manifest_sha256=sha(sdk_manifest), additional_SDK_manifest_sha256=sha(extra_manifest),
        SDK_headers_unchanged=True, sanitizer_leak_detection_enabled=True, commands=records,
        original_oracle_nonwhitespace_bytes_unchanged=True,
        oracle_formatting_proof_sha256=sha(H / 'oracle-formatting.json'),
        source_full48_live_descriptor_budget=dict(
            native=dict(feature_rows=128, threads=256, feature_CTAs=20, static_LDS_bytes=18560,
                activation_fetch_slots_per_thread=2, logical_weight_load_bytes=1945600,
                logical_activation_load_bytes=1228800, stage_barriers_per_CTA=20),
            candidate=dict(feature_rows=64, threads=128, feature_CTAs=40, static_LDS_bytes=12416,
                activation_fetch_slots_per_thread=3, logical_weight_load_bytes=1945600,
                logical_activation_load_bytes=2457600, stage_barriers_per_CTA=20)),
        actual_CMake_or_CTest_execution=False, actual_HIP_compile_or_link=False,
        candidate_ISA_or_device_numerics_qualified=False, performance_measured=False,
        new_GPU_work=False, production_default_changed=False, future_grant=False)
    (H / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CPU_units=len(units), composition_methods=3,
        native_image_bound=True, host_fixture_compiled=True, actual_GPU_or_HIP=False)))


if __name__ == '__main__':
    main()
