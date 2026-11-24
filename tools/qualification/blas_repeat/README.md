<!-- SPDX-License-Identifier: MIT -->
# Synthetic SGEMM repeatability check

This private C17 client tests HC-down SGEMM geometry `M320/K10240` with
`N2048/464/1`, plus a tiny asymmetric fixture. It does not load a model or
measure throughput. Production clients and numerical dispatch are unchanged.

The client calls the same T/N F32 SGEMM ABI on one explicitly verified stream.
It reads the actual pointer, math and atomics modes. It does not change atomics
mode. Each case runs eight times with identical inputs and alternating old
output contents under `beta=0`. The frozen runner clears inherited BLAS/GGML
overrides, records which keys were removed and uses the pinned target runtime.
This does not recover the environment of historical processes.

`ssm-fp64-reference.hip::lie_qual_ssm_dot_fp64` independently calculates four
selected columns and their absolute-product sums on the GPU. The retained
gfx1151 code object uses separate FP64 multiply/add without contraction. Dyadic
cases must match exactly; full-mantissa cases use the declared local FP32
forward-error bound. Every output, not just those columns, must be bit-identical
across eight repetitions and the two independent processes. A tiny known-answer
fixture checks the FP64 oracle itself. No original-weight CPU forward is used.

Configure this directory with CMake to run the HOST lifecycle and reviewer
contracts. `-DLIE_SANITIZERS=ON` enables ASan/UBSan and retains default LSan.
The HOST fake backend refuses original-model dimensions; it is not inference.
The private GPU client links the existing C17 GPU resource/transfer owners,
the pinned HIP/hipBLAS libraries and the qualified embedded FP64 object.
`--build-info` makes no GPU calls. `--run OUTPUT` requires a fresh output directory
and a separately admitted, bounded qualification scope.

[R1225 results and limitations](../../../docs/development/validation/mini-reference-sgemm-r1223-r1226-2026-11-18.json):
112 SGEMMs repeat exactly, 15,384 selected FP64 comparisons pass, and all
195 collected hashes plus local review and external retirement verify. This
qualifies the tested synthetic operator, not whole-model repeatability or Mini
quality. Do not repeat this test unchanged to investigate an unobserved graph edge.
