# SPDX-License-Identifier: MIT
"""GPU-masked local compilation and actual C17/host-sanitizer tests only."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-wave-staging-r638'
commands = [
    ['cmake', '-G', 'Ninja', '-S', str(R / 'tools/qualification/attention_wave_staging'),
     '-B', str(B), '-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
     '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++', '-DCMAKE_HIP_ARCHITECTURES=gfx1151'],
    ['cmake', '--build', str(B), '--parallel', '2'],
    ['ctest', '--test-dir', str(B), '--output-on-failure', '--stop-on-failure',
     '--output-junit', str(H / 'ctest.xml')],
]
results = []
for i, argv in enumerate(commands):
    child = subprocess.run(argv, cwd=R, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (H / ('build-step-' + str(i) + '.log')).write_bytes(child.stdout)
    results.append(dict(argv=argv, actual_exit_code=child.returncode))
    (H / 'build-commands.json').write_text(json.dumps(results, indent=2) + '\n')
    if child.returncode:
        print(child.stdout.decode(errors='replace')[-8000:])
        raise SystemExit(child.returncode)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
sources = ['kernels/hip/qwen_flash/attention_wmma.hpp',
           'kernels/hip/qwen_flash/attention_k_wave_layout.h',
           'tools/qualification/attention-wave-staging.h',
           'tools/qualification/attention-wave-staging.hip',
           'tools/qualification/attention_wave_staging/CMakeLists.txt',
           'tools/qualification/attention-query-group-plan.c',
           'tools/qualification/test-attention-query-group.c',
           'src/models/qwen_attention.c']
objects = {name: dict(path=str(p.relative_to(R)), sha256=sha(p))
           for name in ('attention_wave_staging', 'attention_native_rebuilt')
           for p in (B / 'CMakeFiles' / (name + '.dir')).rglob('*.o')}
assert len(objects) == 2
receipt = dict(passed=True, GPU_used=False, model_inference=False, commands=results,
               CPU_CTests=2, source_sha256={name: sha(R / name) for name in sources},
               objects=objects, native_comparison_requires_retained_parent=True,
               actual_candidate_GPU_launch_verified=False, performance_assessed=False,
               default_changed=False, build_source_sha256=sha(Path(__file__)))
(H / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_CTests=2, HIP_objects=2,
                      GPU_used=False, actual_candidate_GPU_launch_verified=False)))
