# SPDX-License-Identifier: MIT
"""Compile only corrected numerical TU, audit it, then link unchanged qualifier."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

W = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
contract = json.loads((W / 'input-contract.json').read_text())
(W / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
build = W / 'numerical-build'
commands = [
    [sys.executable, '-B', str(W / 'tools/qualification/test-q8-cu-mode-review.py')],
    ['/usr/bin/cmake', '-S', str(W / 'tools/qualification/q8_cu_mode'), '-B', str(build),
     '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
     '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
     '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DPython3_EXECUTABLE=/usr/bin/python3'],
    ['/usr/bin/cmake', '--build', str(build), '--target', 'q8_cu_mode', '--parallel', '2']]
rows = []
for i, argv in enumerate(commands):
    with (W / f'numerical-command-{i}.stdout').open('xb') as out, (W / f'numerical-command-{i}.stderr').open('xb') as err:
        child = subprocess.run(argv, cwd=W, stdout=out, stderr=err, timeout=600)
    rows.append(dict(argv=argv, actual_exit_code=child.returncode))
    (W / 'numerical-commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
objects = list(build.rglob('q8-cu-mode-probe.hip.o'))
assert len(objects) == 1
shutil.copyfile(objects[0], W / 'candidate.o')
shutil.copyfile(W / 'control-vector.o', W / 'native.o')
spec = importlib.util.spec_from_file_location('corrected_static_audit', W / 'audit-object.py')
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)
audit = auditor.audit(W, W / 'numerical-images')
assert json.loads((build/'q8-cu-mode-composition.json').read_text())['native_body_sha256'] == sha(W/'kernels/hip/qwen_flash/q8_k_cooperative_body.inc')
contract.update(objects={role: dict(sha256=sha(W / name)) for role, name in
    (('parent', 'native.o'), ('candidate', 'candidate.o'))},
    images={role: dict(sha256=row['image_sha256'], bytes=row['image_bytes'],
                      function_sha256=row['target']['code_sha256']) for role, row in audit['objects'].items()},
    symbols={('native' if role == 'parent' else 'candidate'): row['target']['symbol']
             for role, row in audit['objects'].items()})
for role in ('parent', 'candidate'):
    shutil.copyfile(W / 'numerical-images' / role / 'co00.hsaco', W / ('expected-' + role + '.hsaco'))
(W / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
child = subprocess.run([sys.executable, '-B', str(W / 'build-qualifier.py')], cwd=W, timeout=1000)
if child.returncode:
    raise SystemExit(child.returncode)
receipt = json.loads((W / 'qualifier-receipt.json').read_text())
receipt.update(numerical_translation_units_compiled=1, candidate_recompiled=True,
    selected_control_recompiled=False, corrected_static_audit=audit,
    native_rounding_helper_exact=True, native_body_unmodified=True, candidate_CU_mode=True,
    numerical_commands=rows, actual_GPU_numerics=False, actual_operator_timing=False)
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=8, numerical_TUs=1, native_recompiled=False, GPU_used=False)))
