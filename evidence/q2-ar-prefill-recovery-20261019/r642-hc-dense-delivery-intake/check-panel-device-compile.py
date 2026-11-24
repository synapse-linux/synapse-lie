# SPDX-License-Identifier: MIT
"""Compile the same checked C17 coordinate header for gfx1151; never launch."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
LLVM = Path('/opt/rocm/llvm/bin')
bundle = H / 'panel-coordinate-gfx1151.o'
image = H / 'panel-coordinate-gfx1151.hsaco'
assert not bundle.exists() and not image.exists()
commands = [
    [str(LLVM/'clang++'), '-x', 'hip', '-std=c++20', '-O2',
     '--offload-device-only', '--offload-arch=gfx1151',
     '-I' + str(R/'kernels/hip/qwen_flash'), '-c',
     str(H/'panel-coordinate-probe.hip'), '-o', str(bundle)],
    [str(LLVM/'clang-offload-bundler'), '--unbundle', '--type=o',
     '--targets=hipv4-amdgcn-amd-amdhsa--gfx1151',
     '--input=' + str(bundle), '--output=' + str(image)],
    [str(LLVM/'llvm-objdump'), '--disassemble', '--mcpu=gfx1151', str(image)],
    [str(LLVM/'llvm-nm'), '--undefined-only', str(image)],
]
env = dict(os.environ, ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1',
           CUDA_VISIBLE_DEVICES='-1')
results = []
for i, argv in enumerate(commands):
    run = subprocess.run(argv, cwd=R, env=env, capture_output=True, timeout=120)
    (H/('panel-device-' + str(i) + '.stdout')).write_bytes(run.stdout)
    (H/('panel-device-' + str(i) + '.stderr')).write_bytes(run.stderr)
    results.append(dict(argv=argv, actual_exit_code=run.returncode))
    (H/'panel-device-commands.json').write_text(json.dumps(results, indent=2)+'\n')
    if run.returncode:
        raise SystemExit(run.returncode)
disassembly = (H/'panel-device-2.stdout').read_bytes()
assert b'<lie_probe_hc_panel_coordinates>' in disassembly
assert b's_endpgm' in disassembly
assert not (H/'panel-device-3.stdout').read_text().strip()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = dict(passed=True, GPU_used=False, model_inference=False,
              performance_assessed=False, target='gfx1151', CXX_standard=20,
              same_header_as_C17_fixture=True, no_unresolved_device_symbols=True,
              source_sha256=sha(H/'panel-coordinate-probe.hip'),
              header_sha256=sha(R/'kernels/hip/qwen_flash/hc_up_panel_layout.h'),
              actual_code_object_sha256=sha(image), commands=results,
              numerical_operator_implemented=False, model_caller_connected=False)
(H/'panel-device-result.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps({k:record[k]for k in ['passed','GPU_used','target',
                                    'same_header_as_C17_fixture']}))
