# SPDX-License-Identifier: MIT
"""Record actual HIP host argument/geometry/error handling with CPU wrappers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
audit = json.loads((H / 'imported-control-audit.json').read_bytes())
assert audit['passed'] and audit['full_native_image_exact']
for field in ('selected_object', 'private_object'):
    assert hashlib.sha256((R / audit[field]['path']).read_bytes()).hexdigest() == audit[field]['sha256']
attempt = H / 'entry-v1'
attempt.mkdir(exist_ok=False)
sources = ['tools/qualification/hc-up-subwave-binding.h', 'tools/qualification/hc-up-subwave-entry.c',
    'tools/qualification/test-hc-up-subwave-entry.cpp', 'tools/qualification/hc_up_subwave_entry/CMakeLists.txt',
    str(Path(__file__).relative_to(R))]
for name in sources:
    target = attempt / 'sources' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((R / name).read_bytes())
B = R / 'build/hc-up-subwave-entry-r716'
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/hc_up_subwave_entry'), '-B', str(B),
     '-DCMAKE_BUILD_TYPE=Debug', '-DLIE_HCU_NATIVE_OBJECT=' + str(R / audit['selected_object']['path']),
     '-DLIE_HCU_PRIVATE_OBJECT=' + str(R / audit['private_object']['path'])],
    ['cmake', '--build', str(B), '--parallel', '1'],
    ['ctest', '--test-dir', str(B), '--output-on-failure', '-j', '1', '-V'],
]
rows = []
for index, command in enumerate(commands):
    with (attempt / f'command-{index}.log').open('xb') as output:
        child = subprocess.run(command, cwd=R, stdout=output, stderr=subprocess.STDOUT, timeout=180)
    rows.append(dict(argv=command, actual_exit_code=child.returncode))
    (attempt / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
text = (B / 'Testing/Temporary/LastTest.log').read_text()
records = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
assert len(records) == 2 and records[0] == records[1]
assert records[0]['actual_object_launches_intercepted'] == 16
assert records[0]['refusals_before_enqueue'] == 54
assert records[0]['seven_pointer_positions_checked'] and records[0]['enqueue_errors_preserved']
record = dict(passed=True, CPU_only=True, GPU_used=False, actual_numerical_objects_used=True,
    normal_and_ASan_UBSan_LSan_tests=2, record=records[0], commands=rows,
    source_sha256={name:hashlib.sha256((R/name).read_bytes()).hexdigest() for name in sources},
    actual_GPU_launch_executed=False, GPU_numerics_verified=False, performance_assessed=False)
(H / 'entry-checks.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
