# SPDX-License-Identifier: MIT
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
argv=['/opt/rocm/llvm/bin/clang++', '-DLIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=1', '-D__HIP_ROCclr__=1', '-I/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/include', '-O3', '-DNDEBUG', '-std=c++20', '--offload-arch=gfx1151', '-O3', '-g', '-ffast-math', '-fno-finite-math-only', '-include', 'chrono', '-o', '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/evidence/q2-ar-prefill-recovery-20261019/r606-selected-sustained-profile/selected-source-device.s', '-x', 'hip', '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/kernels/hip/qwen_flash/attention_fixed_surface.hip', '-DLIE_QWEN_SSM_Q8_BUFFER_ENABLED=1', '-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=0', '--offload-device-only', '-S']
p=subprocess.run(argv,cwd='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration',capture_output=True)
(H/'device-assembly.stdout').write_bytes(p.stdout);(H/'device-assembly.stderr').write_bytes(p.stderr)
out=dict(actual_exit_code=p.returncode,argv=argv,GPU_used=False,selected_binary_changed=False,compiler_assembly_diagnostic_only=True)
(H/'device-assembly-exit.json').write_text(json.dumps(out,indent=2)+'\n');raise SystemExit(p.returncode)
