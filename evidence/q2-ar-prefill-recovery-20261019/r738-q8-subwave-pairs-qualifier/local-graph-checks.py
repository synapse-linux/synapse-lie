# SPDX-License-Identifier: MIT
"""C17 actual graph-view validation in normal and ASan/UBSan/LSan modes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

home = Path(__file__).resolve().parent
root = home.parents[2]
build = root / 'build/q8-subwave-graph-host-r738'
build.mkdir(exist_ok=False)
records = []
env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
for mode in ('normal', 'sanitized'):
    extra = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie'] if mode == 'sanitized' else []
    binary = build / mode
    commands = [['cc', '-std=c17', '-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
        '-Iinclude', '-Itools/qualification', *extra, 'src/models/qwen_vector.c',
        'tools/qualification/test-q8-subwave-pairs-graph.c', '-o', str(binary)], [str(binary)]]
    for index, argv in enumerate(commands):
        result = subprocess.run(argv, cwd=root, env=env, capture_output=True)
        stem = home / (mode + '-' + str(index))
        stem.with_suffix('.stdout').write_bytes(result.stdout)
        stem.with_suffix('.stderr').write_bytes(result.stderr)
        records.append(dict(mode=mode, argv=argv, actual_exit_code=result.returncode))
        if result.returncode:
            (home / 'local-graph-checks.json').write_text(json.dumps(dict(passed=False, commands=records), indent=2) + '\n')
            raise SystemExit(result.returncode if result.returncode > 0 else 1)
output = dict(passed=True, CPU_only=True, GPU_used=False, commands=records,
    normal_and_sanitized_identical=json.loads((home / 'normal-1.stdout').read_text()) == json.loads((home / 'sanitized-1.stdout').read_text()),
    source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
        'tools/qualification/q8-subwave-pairs-graph.h','tools/qualification/test-q8-subwave-pairs-graph.c',
        'tools/qualification/q8-subwave-pairs-binding.h','tools/qualification/q8-k-row-pairs-binding.h','src/models/qwen_vector.c')})
assert output['normal_and_sanitized_identical']
(home / 'local-graph-checks.json').write_text(json.dumps(output, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False, normal_and_sanitized=True)))
