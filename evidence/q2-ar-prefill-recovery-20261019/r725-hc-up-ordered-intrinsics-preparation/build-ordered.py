# SPDX-License-Identifier: MIT
"""One private HIP compile with reassociation disabled inside the candidate."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

W = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
p = read(W / 'contract.json')
for name, digest in p['input_sha256'].items():
    assert sha(W / name) == digest, name
commands = [
    ['/opt/rocm/llvm/bin/clang++', '-DLIE_HCU_IMPORTED_CONTROL=1', '-D__HIP_ROCclr__=1',
     '-I' + str(W), '--rocm-path=/opt/rocm', '-O3', '-DNDEBUG', '-std=c++20',
     '--offload-arch=gfx1151', '-g', '-ffast-math', '-fno-finite-math-only', '-fno-associative-math', '-include', 'chrono',
     '-x', 'hip', '-c', str(W / 'probe.hip'), '-o', str(W / 'candidate.o')],
    ['/usr/bin/c++', '-no-pie', '-Wl,--wrap=main', str(W / 'fixture.o'), str(W / 'entry.o'),
     str(W / 'capture.o'), str(W / 'native.o'), str(W / 'candidate.o'),
     '-L/opt/rocm/lib', '-Wl,-rpath,/opt/rocm/lib', '-lz', '-ldl', '-lamdhip64', '-lhsa-runtime64',
     '-o', str(W / 'fixture')],
    [str(W / 'fixture'), '--build-info'],
]
rows = []
for index, argv in enumerate(commands):
    with (W / f'command-{index}.stdout').open('xb') as output, (W / f'command-{index}.stderr').open('xb') as error:
        child = subprocess.run(argv, cwd=W, stdout=output, stderr=error, timeout=180)
    rows.append(dict(argv=argv, actual_exit_code=child.returncode))
    (W / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
assert read(W / 'command-2.stdout') == p['expected_build_info']
spec = importlib.util.spec_from_file_location('ordered_chain_auditor', W / 'audit-ordered.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
audit = module.audit(W, W / 'numerical-images')
for name, digest in p['input_sha256'].items():
    assert sha(W / name) == digest, name
result = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
              numerical_translation_units_compiled=1, native_control_recompiled=False,
              host_fixture_recompiled=False, native_image_exact=True,
              compiler_chain_boundary_verified=True, static_audit=audit,
              binary=dict(path='fixture', sha256=sha(W / 'fixture')),
              candidate_object=dict(path='candidate.o', sha256=sha(W / 'candidate.o')),
              input_sha256=p['input_sha256'], actual_GPU_numerics=False,
              actual_operator_timing=False, normal_default_changed=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
