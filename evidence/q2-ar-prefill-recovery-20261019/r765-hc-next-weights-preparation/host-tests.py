# SPDX-License-Identifier: MIT
"""Execute actual C17/C++20 coordinate, borrowed-entry and graph tests on CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/hc-next-weights-host-r765'
T = R / 'tools/qualification'
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
mode, = sys.argv[1:]
assert mode in ('normal', 'sanitized')
B.mkdir(parents=True, exist_ok=True)
records = []


def run(name, argv, env=None):
    with (H / (name + '.stdout')).open('xb') as out, (H / (name + '.stderr')).open('xb') as err:
        x = subprocess.run(argv, cwd=R, stdout=out, stderr=err, env=env, timeout=120)
    records.append(dict(name=name, argv=argv, actual_exit_code=x.returncode))
    (H / ('commands-' + mode + '.json')).write_text(json.dumps(records, indent=2) + '\n')
    assert x.returncode == 0, name


if mode == 'normal':
    run('compose', [sys.executable, '-B', str(T / 'prepare-hc-next-weights.py'), str(B)])
    run('composition-controls', [sys.executable, '-B', str(T / 'test-hc-next-weights-compose.py')])
else:
    assert (B / 'source-proof.json').exists()
flags = ['-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-I' + str(R / 'include'),
         '-I' + str(T), '-I' + str(B)]
env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
if mode == 'sanitized':
    flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie']
for kind in ('address', 'binding', 'entry', 'graph'):
    if kind == 'address':
        source, compiler, standard = T / 'test-hc-next-weights-address.c', '/usr/bin/cc', '-std=c17'
    elif kind == 'binding':
        source, compiler, standard = T / 'test-hc-moe-next-binding.c', '/usr/bin/cc', '-std=c17'
    else:
        source, compiler, standard = B / ('actual-next-weights-' + kind + '.cpp'), '/usr/bin/c++', '-std=c++20'
    binary = B / (kind + '-' + mode)
    run('compile-' + kind + '-' + mode, [compiler, standard, *flags, str(source), '-o', str(binary)])
    run('run-' + kind + '-' + mode, [str(binary)], env)
source_paths = [T / n for n in ('hc-next-weights-address.h', 'hc-next-weights-buffer.hpp',
    'hc-next-weights-probe.h', 'hc-next-weights-probe.hip', 'hc-next-weights-compose.py',
    'prepare-hc-next-weights.py', 'test-hc-next-weights-compose.py', 'test-hc-next-weights-address.c',
    'hc_next_weights/CMakeLists.txt')]
out = dict(passed=True, actual_CPU_test_mode=mode, C17_and_CXX20=True, actual_programs_run=4,
    GPU_used=False, HIP_compiled=False, numerical_GPU_qualified=False, commands=records,
    source_sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
(H / ('host-' + mode + '.json')).write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_programs_run=4, mode=mode, GPU_used=False)))
