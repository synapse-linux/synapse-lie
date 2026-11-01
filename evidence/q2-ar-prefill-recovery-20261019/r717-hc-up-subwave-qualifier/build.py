# SPDX-License-Identifier: MIT
"""Build the synthetic host qualifier using exact R716 numerical objects."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r716-hc-up-subwave-preparation'
assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
read = lambda path: json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()
receipt = read(P / 'imported-control-audit.json')
audit = read(P / 'static-audit.json')
assert receipt['passed'] and receipt['full_native_image_exact']
assert read(P / 'entry-checks.json')['passed']
args = []
for role, key in [('NATIVE', 'selected_object'), ('PRIVATE', 'private_object')]:
    pin = receipt[key]
    assert sha(R / pin['path']) == pin['sha256']
    args += ['-DLIE_HCU_' + role + '_OBJECT=' + str(R / pin['path']),
             '-DLIE_HCU_' + role + '_SHA256=' + pin['sha256']]
for row in audit['native_controls']:
    key = 'NATIVE_WITNESS' if 'ILb1E' in row['symbol'] else 'NATIVE_NORMAL'
    args += ['-DLIE_HCU_' + key + '=' + row['symbol']]
for role, key in [('PRIVATE_NORMAL', 'candidate-normal'), ('PRIVATE_WITNESS', 'candidate-witness')]:
    args += ['-DLIE_HCU_' + role + '=' + audit['ISA'][key]['full_metadata']['.name']]
B = R / 'build/hc-up-subwave-qualifier-r717'
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/hc_up_subwave_component'), '-B', str(B),
     '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', *args],
    ['cmake', '--build', str(B), '--parallel', '1'],
    [str(B / 'lie-hc-up-subwave-qualify'), '--build-info'],
]
attempt = H / 'build-v1'
attempt.mkdir(exist_ok=False)
sources = ['tools/qualification/hc-up-subwave-gpu.cpp', 'tools/qualification/hc_up_subwave_component/CMakeLists.txt',
           'tools/qualification/hc-up-subwave-entry.c', 'tools/qualification/hc-up-subwave-binding.h',
           str(Path(__file__).relative_to(R))]
for name in sources:
    target = attempt / 'sources' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((R / name).read_bytes())
rows = []
for index, command in enumerate(commands):
    with (attempt / f'command-{index}.log').open('xb') as output:
        child = subprocess.run(command, cwd=R, stdout=output, stderr=subprocess.STDOUT, timeout=180)
    rows.append(dict(argv=command, actual_exit_code=child.returncode))
    (attempt / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode: raise SystemExit(child.returncode)
binary = B / 'lie-hc-up-subwave-qualify'
record = dict(passed=True, GPU_used=False, model_inference=False, actual_GPU_numerics=False,
    performance_assessed=False, numerical_objects_recompiled=False,
    binary=dict(path=str(binary.relative_to(R)), sha256=sha(binary)),
    imported_numerical_objects={key: receipt[key] for key in ['selected_object', 'private_object']},
    source_sha256={name:sha(R / name) for name in sources}, commands=rows, future_grant=False)
(H / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
