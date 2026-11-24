# SPDX-License-Identifier: MIT
"""Compile the real selected-profile executor against the private entry declaration."""
import hashlib
import json
import os
import shlex
import sys
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/q8-fixed6144-r704'
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
source = B / 'fixed6144-executor.cpp'
commands = []
prefix = sys.argv[1]+'-' if len(sys.argv)==2 else ''


def run(argv, name, cwd=R):
    with (H / (prefix + name + '.log')).open('xb') as log:
        p = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    commands.append(dict(argv=argv, cwd=str(cwd), actual_exit_code=p.returncode))
    (H / (prefix+'caller-compile-commands.json')).write_text(json.dumps(commands, indent=2) + '\n')
    if p.returncode:
        raise SystemExit(p.returncode)


if not source.is_file():
    run(['cmake', '-DREPOSITORY=' + str(R), '-DNATIVE_SIGNATURE=ON',
     '-DOUTPUT_EXECUTOR=' + str(source), '-P',
     str(R / 'tests/qwen_q8_fixed6144_recipe.cmake')], 'caller-source')
database = R / 'build/ssm-group8-model-r698/runtime/compile_commands.json'
hits = [x for x in json.loads(database.read_bytes())
        if x['file'].endswith('/rocm/executor.cpp')]
assert len(hits) == 1
original = hits[0]
argv = original.get('arguments') or shlex.split(original['command'])
assert argv[-1] == original['file'] and '-std=c++20' in argv
objects = {}
for enabled in [0, 1]:
    command = argv.copy()
    obj = B / ('fixed6144-executor-' + str(enabled) + '.o')
    command[command.index('-o') + 1] = str(obj)
    command[-1] = str(source)
    command[1:1] = ['-include', 'chrono', '-DLIE_QWEN_Q8_FIXED6144_DIAGNOSTIC=' + str(enabled)]
    run(command, 'caller-' + str(enabled), Path(original['directory']))
    symbols = subprocess.check_output(['nm', '-u', str(obj)], text=True)
    assert ('lie_hip_qwen_q8_fixed6144' in symbols) == bool(enabled)
    assert ('lie_qwen_q8_fixed6144_plan_make' in symbols) == bool(enabled)
    objects[str(enabled)] = dict(path=str(obj.relative_to(R)),
        sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
        private_entry_reference_present=bool(enabled))
out = dict(passed=True, GPU_used=False, CXX_standard=20, forced_include_chrono_before_HIP=True,
    actual_selected_executor_compiled=True,
    compilation_recipe_source=str(database.relative_to(R)),
    original_recipe_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),
    source=str(source.relative_to(R)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    objects=objects, actual_kernel_calls_verified=False, clients_linked=False,
    model_performance_measured=False, normal_default_changed=False, future_grant=False)
(H / 'caller-compile-result.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_selected_executor_compiled=True,
                     private_entry_reference_ON_only=True, clients_linked=False, GPU_used=False)))
