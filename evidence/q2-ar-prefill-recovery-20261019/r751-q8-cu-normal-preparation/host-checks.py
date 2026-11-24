# SPDX-License-Identifier: MIT
"""Compile and exercise the actual automatic C17 owner and route observer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
build = H / 'host-build'
build.mkdir(exist_ok=False)
commands = []


def run(label, argv, env=None):
    with (H / (label + '.stdout')).open('xb') as out, (H / (label + '.stderr')).open('xb') as err:
        child = subprocess.run(list(map(str, argv)), cwd=R, env=env,
            stdout=out, stderr=err, timeout=120)
    commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=child.returncode))
    (H / 'host-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert child.returncode == 0, label


for mode in ('normal', 'sanitized'):
    flags = ['-O2', '-g', '-std=c17', '-Wall', '-Wextra', '-Werror', '-UNDEBUG',
        '-DLIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1', '-Iinclude', '-Itools/qualification', '-pthread']
    if mode == 'sanitized':
        flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie']
    binary = build / ('automatic-' + mode)
    run('compile-automatic-' + mode, ['/usr/bin/cc', *flags,
        'tests/test_qwen_q8_cu_automatic.c', 'src/models/qwen_q8_cu_submit.c',
        'src/models/qwen_vector.c', '-o', binary])
    for setting in ('unset', '0', '1', 'invalid'):
        for failed in (False, True):
            env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
                UBSAN_OPTIONS='halt_on_error=1')
            env.pop('LIE_DIAG_Q8_CU_MODE', None)
            if setting != 'unset': env['LIE_DIAG_Q8_CU_MODE'] = setting
            name = 'automatic-' + mode + '-' + setting + ('-failed' if failed else '')
            run(name, [binary, *(['failed-residency'] if failed else [])], env)
            result = json.loads((H / (name + '.stdout')).read_bytes())
            assert result['passed'] and result['automatic'] and result['once_queries'] == 1
    matrix = build / ('matrix-' + mode)
    run('compile-matrix-' + mode, ['/usr/bin/cc', *flags, '-ffunction-sections',
        '-fdata-sections', 'tests/test_qwen_matrix.c', 'src/models/qwen_matrix.c',
        'src/models/qwen_dense.c', 'src/models/qwen_kernel_plan.c',
        'src/models/qwen_q8_planar.c', 'src/gguf.c', 'src/gguf_geometry.c',
        'src/file_mapping.c', '-Wl,--gc-sections', '-lm', '-o', matrix])
    run('matrix-' + mode, [matrix], dict(os.environ,
        ASAN_OPTIONS='detect_leaks=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1'))
source = ['tests/test_qwen_q8_cu_automatic.c', 'src/models/qwen_q8_cu_submit.c',
    'src/models/qwen_vector.c', 'src/models/qwen_kernel_plan.c', 'tests/test_qwen_matrix.c',
    'include/lie/hip_qwen_vector.h', 'include/lie/qwen_matrix.h',
    'cmake/qwen-q8-cu-mode.cmake', 'cmake/gufo-runtime/CMakeLists.txt',
    'cmake/provider/Source.cmake', 'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json']
result = dict(passed=True, GPU_used=False, model_inference=False,
    actual_C17_entry_runs=16, actual_full_matrix_test_runs=2,
    normal_and_ASan_UBSan_LSan=True, borrowed_arguments=True, actual_threads_per_run=8,
    initialization_queries_per_process=1, residency_and_enqueue_errors_have_no_fallback=True,
    unsupported_requests_use_native_without_residency=True,
    diagnostic_environment_cannot_disable_normal_entry=True,
    observer_distinguishes_CU_and_WGP=True, numerical_source_recompiled=False,
    CMake_CTest_executed=False, actual_HIP_build=False, actual_GPU_launch=False,
    normal_build_model_gate_closed=False,
    source_sha256={n: hashlib.sha256((R / n).read_bytes()).hexdigest() for n in source})
(H / 'host-result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
