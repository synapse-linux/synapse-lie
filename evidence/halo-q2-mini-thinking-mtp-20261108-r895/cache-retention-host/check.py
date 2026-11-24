# SPDX-License-Identifier: MIT
"""Compile/run a tiny CPU retention diagnostic; no model or GPU access."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
sources = [HOME / 'reproduce.c'] + [ROOT / 'src' / name for name in
    ('prefix_cache.c', 'state.c', 'state_layout.c', 'state_compression.c',
     'cache_policy.c', 'cache_ram.c', 'retention.c')]
assert (ROOT / 'CMakeLists.txt').is_file()
env = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
           CUDA_VISIBLE_DEVICES='-1', ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
           UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
commands = []
for name, flags in [('normal', ['-O1']),
                    ('sanitized', ['-O1', '-g', '-fsanitize=address,undefined',
                                   '-fno-omit-frame-pointer'])]:
    target = HOME / (name + '.bin')
    assert not target.exists(), 'No overwriting an earlier executable'
    argv = ['cc', '-std=c17', '-D_POSIX_C_SOURCE=200809L', '-DLIE_CACHE_UTILITY=1',
            '-DLIE_CHECKPOINT_COMPRESSION=0', '-Wall', '-Wextra',
            '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'src'),
            *flags, *(str(p) for p in sources), '-lm', '-o', str(target)]
    for phase, command in [('compile', argv), ('run', [str(target)])]:
        if phase == 'run' and commands[-1]['actual_exit_code'] != 0:
            break
        done = subprocess.run(command, env=env, text=True, capture_output=True,
                              timeout=45, check=False)
        commands.append(dict(configuration=name, phase=phase, argv=command,
                             actual_exit_code=done.returncode,
                             stdout=done.stdout, stderr=done.stderr))
        if done.returncode:
            break
    if commands[-1]['actual_exit_code']:
        break
report = dict(schema='lie.synthetic-prefix-retention-diagnostic.v1',
    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sources}, commands=commands,
    passed=len(commands) == 4 and all(c['actual_exit_code'] == 0 for c in commands),
    actual_model_or_tokenizer_used=False, production_policy_changed=False,
    native_cause_established=False, performance_claim=False, future_grant=False)
output = HOME / 'result.json'
with output.open('x') as file:
    json.dump(report, file, indent=2)
    file.write('\n')
print(json.dumps(dict(passed=report['passed'],
    command_exit_codes=[c['actual_exit_code'] for c in commands],
    results=[c['stdout'] for c in commands if c['phase'] == 'run'],
    errors=[c['stderr'] for c in commands if c['actual_exit_code']],
    NOT_INFERENCE=True)))
raise SystemExit(0 if report['passed'] else 1)
