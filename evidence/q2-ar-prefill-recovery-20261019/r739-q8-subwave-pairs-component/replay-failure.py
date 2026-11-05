# SPDX-License-Identifier: MIT
"""Strict C17 replay and sanitizers on one complete saved synthetic GPU failure."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

home = Path(__file__).resolve().parent
root = home.parents[2]
archive = home / 'failed-arrays.bin.gz'
download = json.loads((home / 'failed-array-download.json').read_text())
assert download['passed'] and hashlib.sha256(archive.read_bytes()).hexdigest() == download['expected_sha256']
build = root / 'build/q8-subwave-failure-replay-r739'
build.mkdir(exist_ok=False)
commands, outputs = [], []
env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
for mode in ('normal', 'sanitized'):
    extra = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie'] if mode == 'sanitized' else []
    binary = build / mode
    stages = [['cc', '-std=c17', '-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
        '-fno-fast-math', '-ffp-contract=off', *extra, 'tools/qualification/q8-subwave-failure-replay.c',
        '-lz', '-lm', '-o', str(binary)], [str(binary), str(archive)]]
    for index, argv in enumerate(stages):
        child = subprocess.run(argv, cwd=root, env=env, capture_output=True)
        (home / (mode + '-failure-replay-' + str(index) + '.stdout')).write_bytes(child.stdout)
        (home / (mode + '-failure-replay-' + str(index) + '.stderr')).write_bytes(child.stderr)
        commands.append(dict(argv=argv, actual_exit_code=child.returncode))
        if child.returncode:
            (home / 'failure-replay-result.json').write_text(json.dumps(dict(passed=False, commands=commands), indent=2) + '\n')
            raise SystemExit(child.returncode if child.returncode > 0 else 1)
        if index:
            outputs.append(json.loads(child.stdout))
assert outputs[0] == outputs[1]
result = dict(passed=True, GPU_used=False, model_forward=False, commands=commands,
    normal_and_sanitized_identical=True, actual_failed_array_sha256=download['expected_sha256'],
    source_sha256=hashlib.sha256((root / 'tools/qualification/q8-subwave-failure-replay.c').read_bytes()).hexdigest(),
    complete_failure_diagnosis=outputs[0])
(home / 'failure-replay-result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, diagnosis=outputs[0])))
