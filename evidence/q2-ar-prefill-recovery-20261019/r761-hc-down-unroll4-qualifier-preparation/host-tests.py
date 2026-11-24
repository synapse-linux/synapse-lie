# SPDX-License-Identifier: MIT
"""Execute the real CPU graph/reader gates; no HIP or GPU work."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/hc-down-unroll4-qualifier-host-r761'
B.mkdir(parents=True, exist_ok=True)
Q = R / 'tools/qualification'
P = R / 'build/hc-down-unroll4-host-r760'
action = sys.argv[1]
assert action in ('prepare', 'sanitized', 'reader')
commands = []
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def run(name, argv, extra=None, timeout=120):
    env = os.environ.copy()
    if extra: env.update(extra)
    result = subprocess.run(argv, cwd=R, env=env, text=True, capture_output=True, timeout=timeout)
    (H / (name + '.stdout')).write_text(result.stdout)
    (H / (name + '.stderr')).write_text(result.stderr)
    commands.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=result.returncode))
    (H / ('commands-' + action + '.json')).write_text(json.dumps(commands, indent=2) + '\n')
    if result.returncode: raise SystemExit(result.returncode)
    return result.stdout


if action == 'prepare':
    run('composition', [sys.executable, '-B', str(Q / 'test-hc-down-unroll4-fixture-compose.py')])
    cases = [('fixture', 'hc-down-chain-gpu.cpp', 'hc-down-buffer-fixture-body.inc'),
             ('reader-base', 'review-hc-down-chain.py', 'review-hc-down-unroll4-base.py'),
             ('reader', 'review-hc-down-buffer.py', 'review-hc-down-unroll4.py'),
             ('gpu', 'hc-down-buffer-gpu.cpp', 'hc-down-unroll4-gpu.cpp')]
    for kind, source, output in cases:
        run('compose-' + kind, [sys.executable, '-B', str(Q / 'hc-down-unroll4-fixture-compose.py'),
                               kind, str(Q / source), str(B / output)])
    # The same unchanged C17 owner objects already built and tested in R760.
    old_commands = json.loads((H.parent / 'r760-hc-down-unroll4-preparation/commands-build.json').read_bytes())
    assert all(x['actual_exit_code'] == 0 for x in old_commands)
    imports = {}
    for mode in ('normal', 'sanitized'):
        flags = ['-O2', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Iinclude']
        if mode == 'sanitized':
            flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie']
        objects = [P / (name + '-' + mode + '.o') for name in ('qwen_hc', 'qwen_hc_state', 'qwen_token_ops')]
        for p in objects:
            assert p.is_file()
            imports[str(p.relative_to(R))] = sha(p)
        binary = B / ('hc-down-unroll4-graph-' + mode)
        run('link-' + mode, ['cc', '-std=c17', *flags, str(Q / 'test-hc-down-buffer-graph.c'),
                            *map(str, objects), '-o', str(binary)])
        run('link-origin-' + mode, ['c++', '-std=c++20', *flags,
            str(Q / 'test-hc-payload-aligned.cpp'), '-o', str(B / ('hc-payload-origin-' + mode))])
    (H / 'imported-C17-objects.json').write_text(json.dumps(imports, indent=2) + '\n')
    run('graph-normal', [str(B / 'hc-down-unroll4-graph-normal')])
    run('origin-normal', [str(B / 'hc-payload-origin-normal')])
elif action == 'sanitized':
    run('graph-sanitized', [str(B / 'hc-down-unroll4-graph-sanitized')],
        {'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1', 'UBSAN_OPTIONS':'halt_on_error=1'})
    run('origin-sanitized', [str(B / 'hc-payload-origin-sanitized')],
        {'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1', 'UBSAN_OPTIONS':'halt_on_error=1'})
else:
    run('reader', [sys.executable, '-B', str(Q / 'test-hc-down-unroll4-review.py'),
                   '--reader', str(B / 'review-hc-down-unroll4.py')], timeout=300)
result = dict(passed=True, CPU_only=True, GPU_used=False, action=action,
    actual_commands=len(commands), HIP_compiled=False, actual_GPU_tested=False,
    model_or_operator_throughput_claimed=False,
    command_record_sha256=sha(H / ('commands-' + action + '.json')),
    generated_files={str(p.relative_to(R)):sha(p) for p in B.glob('*') if p.is_file()})
(H / ('result-' + action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k:result[k] for k in ['passed', 'CPU_only', 'GPU_used', 'action', 'actual_commands']}))
