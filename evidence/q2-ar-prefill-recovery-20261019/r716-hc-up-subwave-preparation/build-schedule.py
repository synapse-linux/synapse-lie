# SPDX-License-Identifier: MIT
"""Build and run only synthetic C17 coordinate/addition-tree checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
build = R / 'build/hc-up-subwave-schedule-r716'
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/hc_up_subwave'), '-B', str(build), '-DCMAKE_BUILD_TYPE=Debug'],
    ['cmake', '--build', str(build), '--parallel', '1'],
    ['ctest', '--test-dir', str(build), '--output-on-failure', '-j', '1', '-V'],
]
rows = []
for index, command in enumerate(commands):
    child = subprocess.run(command, cwd=R, capture_output=True, timeout=180)
    (H / f'schedule-command-{index}.stdout').write_bytes(child.stdout)
    (H / f'schedule-command-{index}.stderr').write_bytes(child.stderr)
    rows.append(dict(argv=command, actual_exit_code=child.returncode))
    assert child.returncode == 0, (command, child.returncode, child.stderr.decode(errors='replace'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
sources = ['tools/qualification/hc-up-subwave-map.h', 'tools/qualification/test-hc-up-subwave-map.c',
           'tools/qualification/hc_up_subwave/CMakeLists.txt', str(Path(__file__).relative_to(R))]
record = dict(passed=True, CPU_only=True, GPU_used=False, model_inference=False,
    numerical_GPU_qualification=False, performance_assessed=False,
    normal_and_ASan_UBSan_LSan_tests=2, commands=rows,
    source_sha256={name: sha(R / name) for name in sources}, future_grant=False)
(H / 'schedule-checks.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
