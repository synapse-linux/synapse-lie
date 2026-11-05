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
    [sys.executable, '-B', str(W / 'tools/qualification/test-q8-subwave-pairs-compose.py')],
    ['/usr/bin/cmake', '-S', str(W / 'tools/qualification/q8_subwave_pairs'), '-B', str(build),
     '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
     '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
     '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DPython3_EXECUTABLE=/usr/bin/python3'],
    ['/usr/bin/cmake', '--build', str(build), '--target', 'q8_subwave_pairs', '--parallel', '2']]
rows = []
for i, argv in enumerate(commands):
    with (W / f'numerical-command-{i}.stdout').open('xb') as out, (W / f'numerical-command-{i}.stderr').open('xb') as err:
        child = subprocess.run(argv, cwd=W, stdout=out, stderr=err, timeout=600)
    rows.append(dict(argv=argv, actual_exit_code=child.returncode))
    (W / 'numerical-commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
objects = list(build.rglob('q8-subwave-pairs-probe.hip.o'))
assert len(objects) == 1
shutil.copyfile(objects[0], W / 'candidate.o')
shutil.copyfile(W / 'control-vector.o', W / 'native.o')
spec = importlib.util.spec_from_file_location('corrected_static_audit', W / 'audit-object.py')
auditor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auditor)
audit = auditor.audit(W, W / 'numerical-images')
assert audit['objects']['candidate']['image_sha256'] != contract['old_failed_candidate_image_sha256']
body = (build / 'q8-subwave-pairs-body.inc').read_text()
assert 'Q8Materialize(native_q8::warp_reduce_sum<16>(sum[0]))' in body
assert 'Q8Materialize(native_q8::warp_reduce_sum<16>(sum[1]))' in body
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
    candidate_source_materializes_both_final_partials=True,
    numerical_commands=rows, actual_GPU_numerics=False, actual_operator_timing=False)
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=5, numerical_TUs=1, native_recompiled=False, GPU_used=False)))
