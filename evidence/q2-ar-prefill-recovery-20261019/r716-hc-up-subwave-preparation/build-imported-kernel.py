# SPDX-License-Identifier: MIT
"""Compile a private HC candidate locally; never load or execute GPU code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
reference = R / 'build/attention-tagged-model-r714/source/src/models/qwen38_flash_next/kernels/rocm/q2_hc_scalar_up_mix.inc'
want = '232c4e2e421296d1e6b9b724ceb4dac0136d7cd0f7ec28eab6c81e42111a01f0'
assert hashlib.sha256(reference.read_bytes()).hexdigest() == want
parent = H / 'native-control.inc'
if parent.exists():
    assert parent.read_bytes() == reference.read_bytes()
else:
    parent.write_bytes(reference.read_bytes())
attempt = H / 'kernel-build-imported-v2'
attempt.mkdir(exist_ok=False)
sources = ['tools/qualification/hc-up-subwave-map.h', 'tools/qualification/hc-up-subwave-compose.py',
           'tools/qualification/hc-up-subwave-probe.hip',
           'tools/qualification/hc_up_subwave_kernel/CMakeLists.txt',
           'kernels/hip/qwen_flash/scalar.hpp', str(Path(__file__).relative_to(R))]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for name in sources:
    target = attempt / 'sources' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((R / name).read_bytes())
build = R / 'build/hc-up-subwave-imported-r716'
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/hc_up_subwave_kernel'), '-B', str(build),
     '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_COMPILER=/usr/bin/c++',
     '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
     '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DLIE_HCU_IMPORTED_CONTROL=ON', '-DLIE_HCU_PARENT_SOURCE=' + str(parent)],
    ['cmake', '--build', str(build), '--parallel', '1'],
]
rows = []
for index, command in enumerate(commands):
    with (attempt / f'command-{index}.log').open('xb') as output:
        child = subprocess.run(command, cwd=R, stdout=output, stderr=subprocess.STDOUT, timeout=300)
    rows.append(dict(argv=command, actual_exit_code=child.returncode))
    (attempt / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
objects = list((build / 'CMakeFiles/hc_up_subwave.dir').rglob('*.o'))
assert len(objects) == 1
record = dict(passed=True, GPU_used=False, actual_GPU_numerics=False,
    model_inference=False, performance_assessed=False, normal_default_changed=False,
    parent_source=dict(path=str(reference.relative_to(R)), sha256=want,
                       retained_exact_copy=str(parent.relative_to(R))),
    objects={str(path.relative_to(R)): sha(path) for path in objects},
    source_sha256={name: sha(R / name) for name in sources}, commands=rows,
    control_is_imported_original=True, native_selected_ISA_parity_verified=False, actual_private_launch_verified=False,
    future_grant=False)
(H / 'kernel-build-imported.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
