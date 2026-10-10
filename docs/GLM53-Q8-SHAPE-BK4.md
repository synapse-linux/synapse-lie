<!-- SPDX-License-Identifier: MIT -->
# Shape-selected Q8 dense I8 stage

`LIE_GLM53_Q8_DENSE_I8_BK4` adapts Kyojin's per-shape GEMM dispatch policy to
the original antirez Q8_0 path. At prefill batch sizes of at least 96, only
K4096/M8192 and K8192/M4096 select the existing
`W8A8BlockedWmmaGEMMKernel<128,128,4,4,2>` body. Other shapes, Q8_0 weight
bytes, Q8_1 activation quantization, output accumulation order and all decode
dispatch stay unchanged. The generic option is OFF; the named Kyojin candidate
build enables it for grouped integration and performance evaluation.

This is a source-level scheduling transfer, not a copy of Kyojin's EXL3 or
rocBLAS GEMM. The selected I8 body processes four 32-element K blocks per LDS
stage instead of two, matching the existing experimental wide-Q8 BK4 variant.
That can halve the loop's stage count for these shapes while increasing LDS
use. The prior K16384/M4096 BK4 object used 203 VGPR, zero spills and 36,864
bytes LDS versus 180 VGPR and 18,432 bytes for BK2. That resource result warns
of occupancy risk; it does not predict resource counts or speed for these
shapes. No new model rate or performance gain is claimed.

The C17 planner reports a distinct I8-BK4 mode only for the two exact shapes
and T>=96, preserving I8 scratch sizes. Host geometry tests with the option ON
and OFF pass; they cover T=95/96/97 and verify all other tested shapes retain
their prior mode. The full `KyojinCandidate.cmake` HIP benchmark builds and
reports build info with the option active; the executor-contract CTest passes
both in the composed profile and with the option OFF. The original-weight device fixture
includes both shapes for the final grouped GPU suite; it has not been run for
this candidate. Exact build and test records are in
[`evidence/glm53-q8-shape-bk4-r1/build.json`](../evidence/glm53-q8-shape-bk4-r1/build.json).
