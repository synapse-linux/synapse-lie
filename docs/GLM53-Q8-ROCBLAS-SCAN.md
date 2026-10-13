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

The probe and independent reviewer compile/parse locally with the GPU
masked. A GPU result will require a new frozen five-original-FD `.157`
window. If the measured weighted GEMM gain does not clear the 40.55% gate,
the next PP port should target the larger routed IQ2/DSA costs rather than
put this tuner into the model executor. Passing this gate is still only an
operator screen; full original-model PP requires its own matched ABBA pair.
