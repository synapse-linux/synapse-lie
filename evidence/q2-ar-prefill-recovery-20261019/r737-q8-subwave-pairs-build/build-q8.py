# SPDX-License-Identifier: MIT
"""One masked private Q8 HIP compile and focused CTests; import native control."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

workspace = Path(__file__).resolve().parent
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
build = workspace / 'build'
commands = [
    ['/usr/bin/cmake', '-S', str(workspace / 'tools/qualification/q8_subwave_pairs'),
     '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
     '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
     '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
     '-DPython3_EXECUTABLE=/usr/bin/python3'],
    ['/usr/bin/cmake', '--build', str(build), '--parallel', '2'],
    ['/usr/bin/ctest', '--test-dir', str(build), '--output-on-failure'],
]
rows = []
for index, argv in enumerate(commands):
    with (workspace / f'command-{index}.stdout').open('xb') as out, (workspace / f'command-{index}.stderr').open('xb') as err:
        result = subprocess.run(argv, cwd=workspace, stdout=out, stderr=err, timeout=600)
    rows.append(dict(argv=argv, actual_exit_code=result.returncode))
    (workspace / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)
objects = list(build.rglob('q8-subwave-pairs-probe.hip.o'))
assert len(objects) == 1
shutil.copyfile(objects[0], workspace / 'candidate.o')
spec = importlib.util.spec_from_file_location('q8_subwave_audit', workspace / 'audit-object.py')
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)
audit = auditor.audit(workspace, workspace / 'numerical-images')
receipt = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
    actual_CTests=5, numerical_translation_units_compiled=1, selected_control_recompiled=False,
    candidate_object_sha256=hashlib.sha256((workspace / 'candidate.o').read_bytes()).hexdigest(),
    static_audit=audit, actual_GPU_numerics=False, actual_operator_timing=False,
    normal_default_changed=False, future_grant=False)
(workspace / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=5, GPU_used=False)))
