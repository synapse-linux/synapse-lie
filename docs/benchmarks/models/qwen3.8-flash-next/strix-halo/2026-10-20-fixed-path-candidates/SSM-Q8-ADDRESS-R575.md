<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 addressing compiler gate — R575

GPU-masked compiler/C17 checks only. No device execution, raw-byte transport,
SSM numerical modification, model inference or timing claim.

C17 enumerates all1,310,720native Q8blocks exactly once,3,932,160scale/code
loads over44,564,480bytes. Every2byte alignment phase is accepted; bounds,
capacity/overflow and13invalid coordinates refuse without partial output.
Normal and ASan/UBSan/LSan CTests pass. No model payload is read.

The installed ROCm7.2.4/AMDclang22accepts typed buffer-resource builtins.
Actual gfx1151code emits two128bit buffer loads and one16bit scale load,
without fabricated alignment or an out-of-bounds trick. No CK library is
included or linked; read-only installed SDK reference headers are hash-bound.
The descriptor flags are0x31004000and the extent is the exact original tensor.

| Minimal raw-byte copy probe | Global | Buffer |
| --- | ---: | ---: |
| VGPR | 10 | 10 |
| SGPR | 4 | 8 |
| Instruction packets | 22 | 26 |
| Scratch/LDS | 0 | 0 |

The minimal global probe already emits a scalar64bit base plus32bit lane
offset. The buffer form adds resource setup. These are compiler-only copy
probes,not SSM latency or register results. The actual retained SSM uses
vector64bit addresses at its weight reads. The next comparison must therefore
include native-pointer64,offset32-global and offset32-buffer arms;forcing a
buffer instruction alone does not establish an addressing gain.

The first checker exits1because it assumed16explicit pointer bytes were the
whole kernel argument frame. Metadata actually has16explicit plus256HIP
implicit bytes because the probe reads runtime blockDim. Both full272byte
frames and all15metadata argument records are now checked. Initial source,
failed exit and logs remain. The correction reuses the same immutable object,
LLVM IR and accepted CPU checks; no recompilation or repeat test.

Actual raw-byte/2byte-alignment transport,original SSM arrays/FP64,actual graph
arguments and complete-operator timing remain pending. NormalR509/R520 and
MTPpause stay;no newGPU admission or futuregrant.

[Receipt](../../../../../development/validation/qwen-ssm-q8-address-preparation-2026-10-29.json).
