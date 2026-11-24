<!-- SPDX-License-Identifier: MIT -->
# Fixed-caller ISA intake — R452, CPU-only

Read the exact selected R420 modules and ELF-bounded functions behind R451's
current R421/R432 stage costs. No new kernel, build, device work or rate follows
this intake. Caller-source hashes bind commit `a065804db`; the following private
preparation does not alter the existing selected caller or numerical body.

| Path | Current final8K chunk | Explicit args/frame | Executed static kernarg loads | Static packets |
|---|---:|---:|---|---:|
| Q8 SSM projection/convolution | 153.248ms/36calls | 12/160B | `[0,32)` and `[72,88)` | 3877 |
| F16 HC down/SiLU | 87.247ms/96calls | 10/60B | `[24,40)`, `[0,16)`, `[40,44)`, `[16,24)`, `[48,56)`, `[56,60)` | 674 |

SSM already compiles M16384/K2560. Its ISA never loads those two arguments,
the three unused mixed-output pointers or the72-byte attention aggregate.
Only six arguments have loaded bytes: weights, input, raw output, batch,
convolution weights and convolution output. The full module and selected
function equal the previous Q8 audit, including all function bytes. Removing
those unused signature fields alone does not demonstrate an instruction saving;
do not repeat the existing fixed-M/K SSM optimization.

HC still loads every argument. Its current ordinary-prefill C17 guard is2048rows;
the enqueue supplies M320/K10240/T2048/ldw10240/ldx10240/scale0.25. Those six
scalars occupy24loaded bytes. Its remaining four pointers publish both F32 and
F16 outputs. Source constants and static load coverage are demonstrated; actual
model kernel-argument capture and dynamic argument-load latency are not.

This supports one distinct HC hypothesis: bind those already-fixed caller fields
in code while preserving BM64/BN32/BK256/NBUF1, native global/LDS ownership,
lookahead, two ordered F32 K16 chains, both rounding boundaries, all barriers and
both output publications. Tail/unsupported calls must retain the generic chain.
The prior BK128/NBUF1 negative result remains applicable to that different axis.
No measured occupancy, DRAM ceiling, numerical qualification or speed claim.

[Structured intake](../../../../../development/validation/qwen-fixed-caller-ISA-intake-2026-10-27.json).
[Private static preparation](HC-FIXED-SURFACE-R453.md).
