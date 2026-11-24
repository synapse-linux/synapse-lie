# SPDX-License-Identifier: MIT
"""Actual C17/C++20 entry tests; no HIP compilation or numerical model forward."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/hc-down-unroll4-host-r760'
B.mkdir(parents=True, exist_ok=True)
commands = []


def run(name, argv, extra=None):
    env = os.environ.copy()
    if extra: env.update(extra)
    result = subprocess.run(argv, cwd=R, env=env, text=True, capture_output=True, timeout=120)
    (H / (name + '.stdout')).write_text(result.stdout)
    (H / (name + '.stderr')).write_text(result.stderr)
    commands.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=result.returncode))
    (H / ('commands-' + sys.argv[1] + '.json')).write_text(json.dumps(commands, indent=2) + '\n')
    if result.returncode: raise SystemExit(result.returncode)
    return result.stdout


action = sys.argv[1]
assert action in ('build', 'sanitized')
if action == 'build':
    run('composition', [sys.executable, '-B', 'tools/qualification/test-hc-down-unroll4-compose.py'])
    run('compose', [sys.executable, '-B', 'tools/qualification/hc-down-unroll4-compose.py',
        'kernels/hip/qwen_flash/hc_down_f16_body.inc', str(B / 'hc-down-unroll4-body.inc')])
    for mode in ('normal', 'sanitized'):
        flags = ['-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Iinclude']
        link = []
        if mode == 'sanitized':
            flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie']
            link = ['-fsanitize=address,undefined', '-no-pie']
        objects = []
        for name in ('qwen_hc', 'qwen_hc_state', 'qwen_token_ops'):
            obj = B / (name + '-' + mode + '.o')
            run('compile-' + name + '-' + mode,
                ['cc', '-std=c17', *flags, '-c', 'src/models/' + name + '.c', '-o', str(obj)])
            objects.append(str(obj))
        binary = B / ('hc-down-unroll4-entry-' + mode)
        run('link-' + mode, ['c++', '-std=c++20', *flags,
            'tools/qualification/test-hc-down-unroll4-entry.cpp', *objects, *link, '-o', str(binary)])
    run('entry-normal', [str(B / 'hc-down-unroll4-entry-normal')])
else:
    binary = B / 'hc-down-unroll4-entry-sanitized'
    run('entry-sanitized', [str(binary)], {'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1',
        'UBSAN_OPTIONS':'halt_on_error=1'})
result = dict(passed=True, CPU_only=True, GPU_used=False, action=action,
    actual_commands=len(commands), C_standard=17, CXX_standard=20,
    HIP_compiled=False, GPU_numerical_qualified=False, performance_measured=False,
    commands_sha256=hashlib.sha256((H / ('commands-' + action + '.json')).read_bytes()).hexdigest())
(H / ('result-' + action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
