# SPDX-License-Identifier: MIT
"""Build private attention QK-pruning candidates and CPU tests with GPU masked."""
import json
import os
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-qk-prune-r710'
assert all(os.environ.get(k) == '-1' for k in
           ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/attention_qk_prune'), '-B', str(B),
     '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=/usr/bin/cc',
     '-DCMAKE_CXX_COMPILER=/usr/bin/c++', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
     '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],
    ['cmake', '--build', str(B), '--parallel', '1']]
results = []
for i, command in enumerate(commands):
    with (H / ('build-r2-' + str(i) + '.log')).open('xb') as output:
        process = subprocess.run(command, cwd=R, stdout=output, stderr=subprocess.STDOUT)
    results.append(dict(argv=command, actual_exit_code=process.returncode))
    (H / 'build-r2-commands.json').write_text(json.dumps(results, indent=2) + '\n')
    if process.returncode:
        raise SystemExit(process.returncode)
print(json.dumps(dict(passed=True, GPU_used=False, private_objects_built=True,
                     CPU_tests_built=True, actual_GPU_numerics=False)))
