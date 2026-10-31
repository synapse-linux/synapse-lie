# SPDX-License-Identifier: MIT
"""Build and run CPU integer proofs, including ASan/UBSan/LSan; no GPU use."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-k-wave-layout-r637'
commands = [
    ['cmake', '-S', str(R / 'tools/qualification/attention_k_wave_layout'), '-B', str(B),
     '-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_C_COMPILER=/usr/bin/cc'],
    ['cmake', '--build', str(B), '--parallel', '2'],
    ['ctest', '--test-dir', str(B), '--output-on-failure', '--stop-on-failure'],
    [str(B / 'attention_k_layout'), '--dump-layout'],
]
results = []
for index, command in enumerate(commands):
    result = subprocess.run(command, cwd=R, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (H / ('layout-step-' + str(index) + '.log')).write_bytes(result.stdout)
    results.append(dict(argv=command, actual_exit_code=result.returncode))
    (H / 'layout-commands.json').write_text(json.dumps(results, indent=2) + '\n')
    assert result.returncode == 0, result.stdout.decode(errors='replace')[-3000:]
    if index == 3:
        proof = json.loads(result.stdout)
        assert proof['passed'] and proof['integer_layout_only'] and len(proof['slots']) == 512
        (H / 'compiled-layout.json').write_bytes(result.stdout)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
result = dict(passed=True, GPU_used=False, integer_layout_only=True, commands=results,
              CPU_CTests=2, sanitizers='address,undefined,leaks',
              binaries={name:dict(path=str((B / name).relative_to(R)),sha256=sha(B / name))
                        for name in ('attention_k_layout', 'attention_k_layout_sanitized')},
              source_sha256={name:sha(R / name) for name in (
                  'kernels/hip/qwen_flash/attention_k_wave_layout.h',
                  'tools/qualification/test-attention-k-wave-layout.c',
                  'tools/qualification/attention_k_wave_layout/CMakeLists.txt')},
              numerical_GPU_gate_executed=False,performance_assessed=False,
              normal_default_changed=False, audit_source_sha256=sha(Path(__file__)))
(H / 'layout-build.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_CTests=2, GPU_used=False, compiled_map_slots=512)))
