<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 reconstruction: per-shape rocBLAS solution scan

Kyojin's pinned ROCm `hgemm.cu` enumerates rocBLAS GEMM solutions and times
them by shape before selecting a winner. LIE's existing original-Q8_0
reconstruction path instead calls default HIPBLAS. The source pin is Kyojin
`9b43d671640f`, `hgemm.cu` SHA256
`7d36d56cbb9ebbe1351d33bd0cc369da3185260b5f0550f3a8ae350822fca43c`.
The LIE probe is first-party MIT code; it does not import Kyojin's EXL3
unpacker or model representation.

`tools/glm53-q8-rocblas-scan.hip.cpp` uses exactly the GEMM dimensions,
transposes, F16 operands and output, F32 accumulation, and `K+64` activation
row pitch of LIE's `q8_recon_hgemm.hip.cpp`. It scans both reached dense
forms at 2,048 tokens: `K4096/M8192` and `K8192/M4096`. Device operands are
deterministic synthetic values; no original model is loaded, hashed or
converted. It records the default HIPBLAS time, every enumerated rocBLAS
solution, four finalist retimings and output-bit differences for the winner.
Numerical differences are diagnostic, not a performance veto.

The saved full-request profile measures **3.09555 s** of F16 GEMM and an
approximately **1.25542 s** full-operator deficit against native W8A8.
Keeping unpack, input conversion and output widening fixed, tuned GEMM must
save **40.55%** of its time merely to tie native Q8. If a separate F32-output
port removed the 0.138 s widening pass at zero new cost, the GEMM would
still need approximately **36.1%**. Kyojin reports 20–35% for its own EXL3
shapes, which does not establish a win on LIE's Q8_0 shapes.

The `.157` five-original-FD window completed both GPU commands and independent
timing review with exit 0; all 28 collected artifact hashes verify. The
K4096/M8192 shape had 66 valid solutions and improved 5.22976→4.90817 ms
(+6.15% GEMM). K8192/M4096 also had 66 valid solutions and improved
5.27819→4.81262 ms (+8.82% GEMM). The combined timing improvement is
**7.49%**, far below the **40.56%** saved full-operator break-even. The
per-shape tuner therefore stays out of the GLM executor. This is a synthetic
GEMM screen, not a measured whole-model PP improvement.

The frozen probe had a numerical-diagnostic bug: rocBLAS returned valid
*negative* signed solution indices, but the probe performed the output-bit
comparison only for nonnegative indices. Its logged zero differences mean
the comparison was skipped, not that the outputs matched. The source and
reviewer now carry an explicit `winner_is_default` flag and require
`output_comparison_performed` for a selected solution. A GPU-masked rebuild
and a local reviewer contract check pass; the frozen GPU evidence remains
unchanged, and no extra inference was run merely for this diagnostic.
Numerical differences would not veto a measured speedup.

Strong closure SHA256
`48f53b3eb11a6e96653b858d18dde162bf15d209a699061107c73ed19d1fe550`;
five-FD release SHA256
`c632ee090307b85ed3cc6a83795584b43fe42e04d9675b495ccf6335e3124ecf`.
The external checker exited 0 with two empty owned-process scans, empty KFD,
ports 8000/19880 free, unchanged model metadata and all five original locks
reacquired/released. No `.157` GLM job or future grant remains.
[Result and limits](../config/glm53-q8-rocblas-scan-157-20261013-r1-results.json).
