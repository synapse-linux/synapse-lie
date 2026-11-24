# SPDX-License-Identifier: MIT
"""Reproduce the private Q8 mapping checks; no HIP or model execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--mode', choices=('normal', 'sanitized'), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    args.output.mkdir(parents=True, exist_ok=False)
    args.build.mkdir(parents=True, exist_ok=False)
    sources = sorted(set(root.glob('tools/qualification/*q8-subwave-pairs*')) | {
        root / 'src/models/qwen_vector.c', root / 'include/lie/qwen_vector.h',
        root / 'tools/qualification/q8-k-row-pairs-binding.h',
        root / 'kernels/hip/qwen_flash/q8_ahead_body.inc',
        root / 'kernels/hip/qwen_flash/q8_native_math.hpp',
        root / 'kernels/hip/qwen_flash/vector.hip', Path(__file__).resolve(),
    })
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources if p.is_file()}
    includes = ['-Iinclude', '-Itools/qualification']
    options = ['-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-ffp-contract=off']
    sanitizer = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie'] \
        if args.mode == 'sanitized' else []
    link = ['-fsanitize=address,undefined', '-no-pie'] if sanitizer else []
    obj = str(args.build / 'qwen-vector.o')
    ctest = str(args.build / 'map-c17')
    cpptest = str(args.build / 'mapping-and-entry-cxx20')
    commands = [
        ('composition', ['python3', '-B', 'tools/qualification/test-q8-subwave-pairs-compose.py']),
        ('compile-c17-planner', ['cc', '-std=c17', *options, *sanitizer, *includes,
                               '-c', 'src/models/qwen_vector.c', '-o', obj]),
        ('compile-c17-headers', ['cc', '-std=c17', *options, *sanitizer, *includes,
                               'tools/qualification/test-q8-subwave-pairs-map.c',
                               obj, *link, '-o', ctest]),
        ('compile-cxx20-contracts', ['c++', '-std=c++20', *options, *sanitizer, *includes,
                                   'tools/qualification/test-q8-subwave-pairs.cpp',
                                   obj, *link, '-o', cpptest]),
        ('run-c17-headers', [ctest]),
        ('run-cxx20-contracts', [cpptest]),
    ]
    env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
               CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', LC_ALL='C',
               ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
               UBSAN_OPTIONS='halt_on_error=1')
    steps = []
    for label, argv in commands:
        started = time.monotonic()
        with (args.output / (label + '.log')).open('xb') as log:
            result = subprocess.run(argv, cwd=root, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        steps.append(dict(label=label, argv=argv, exit_code=result.returncode,
                          elapsed_s=time.monotonic() - started))
        print(json.dumps(steps[-1]), flush=True)
        if result.returncode:
            break
    unchanged = all(hashlib.sha256((root / p).read_bytes()).hexdigest() == sha
                    for p, sha in hashes.items())
    passed = len(steps) == len(commands) and all(x['exit_code'] == 0 for x in steps) and unchanged
    report = dict(passed=passed, mode=args.mode, CPU_only=True, GPU_used=False,
                  HIP_compilation=False, GPU_numerics_verified=False,
                  performance_measured=False, sources_unchanged=unchanged,
                  source_sha256=hashes, steps=steps)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
