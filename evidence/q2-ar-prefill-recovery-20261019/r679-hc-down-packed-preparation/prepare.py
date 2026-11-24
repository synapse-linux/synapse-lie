# SPDX-License-Identifier: MIT
"""GPU-masked current-parent HC packed-layout and token-reuse preparation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

R = Path(__file__).resolve().parents[3]
H = Path(__file__).resolve().parent
B = R/'build/hc-down-packed-r679-r2'
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
active = json.loads((H.parent/'r677-iq2-header-reuse-model8k/window-plan.json').read_bytes())
def check_frozen():
    for group in ('source_sha256', 'analysis_source_sha256'):
        for name, expected in active[group].items():
            assert hashlib.sha256((R/name).read_bytes()).hexdigest() == expected, name
check_frozen()
commands = []
steps = [('configure', ['cmake', '-G', 'Ninja', '-S', str(R/'tools/qualification/hc_down_packed'),
    '-B', str(B), '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']),
    ('build', ['cmake', '--build', str(B), '--parallel', '2']),
    ('CTest', ['ctest', '--test-dir', str(B), '-V', '--output-on-failure', '-j', '1'])]
for label, argv in steps:
    with (H/(label+'.log')).open('xb') as log:
        result = subprocess.run(argv, cwd=R, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    commands.append(dict(label=label, argv=argv, actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    print(label, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
check_frozen()
obj = next(B.glob('CMakeFiles/hc_down_packed.dir/**/*.hip.o'))
(H/'build-result.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    object=dict(path=str(obj.relative_to(R)), sha256=hashlib.sha256(obj.read_bytes()).hexdigest()),
    CPU_CTests=8, numerical_GPU_qualified=False, performance_assessed=False,
    R677_frozen_sources_unchanged=True, normal_default_changed=False,
    commands=commands), indent=2)+'\n')
