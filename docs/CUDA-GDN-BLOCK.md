# C17 original-weight DeltaNet branch

The optional `lie_cuda_gdn` library now composes the complete numerical branch:
**affine32 input projection → DeltaNet → affine32 output projection**. C17 owns
the shape/buffer/stream contract and submission order. This branch can be called
without HTTP; it is not yet a complete transformer layer or model executor.
Hyper-connection readout/writeback and the complete model graph remain required.

## Loading original weights

`lie_qwen_gdn_weights` binds a selected linear-attention layer against the pinned
C Safetensors index and typed Qwen configuration. Binding reads no payload and
owns five affine4 views, borrowing the index until close. It rejects unsupported
heads/dimensions, non-linear layers, incompatible matrix shapes and parameter
types instead of silently selecting another representation.

The new generic `lie_affine4_stack_plan/read` functions concatenate 1..64
same-width matrix views in row order while preserving separate words, scales
and biases sections. No floating-point dequantization/requantization or extra
read-time allocation occurs. The reader checks every contributing shard again
after the last matrix, so an earlier shard's ordinary mutation invalidates the
whole destination. As with existing reads, stat checks are not hostile-write
protection or immutable content identity.

For Qwen, the input is stacked as `in_proj_qkv`, `in_proj_z`, `in_proj_b`,
`in_proj_a`: **16480 × 2560** for the downloaded checkpoint. `out_proj` is
**2560 × 6144**. Existing C fragment packing preserves all nibbles/BF16 parameter
bits and applies only the established padding/permutation. The loader separately
reads BF16 convolution `[10240,4,1]`, A_log `[48]`, dt_bias `[48]` and norm `[128]`.
Only A_log/dt_bias expand to F32 by exact bit expansion; convolution and norm stay
BF16. Parameter offsets are 16-byte aligned and little-endian. This is input
staging, not CPU inference. Loading remains blocking work for a loading/I/O owner,
not the HTTP loop or an active device owner.

Each original-weight test reads **36280768 payload bytes** from layer zero:
26368000 stacked input, 9830400 output and 82368 source parameter bytes. Device
parameter staging is 82560 bytes because A_log/dt_bias widen. The original
checkpoint stays read-only; no conversion, new model format or full load occurs.

## Asynchronous composition

`include/lie/cuda_gdn_block.h` declares additive ABI 1. It connects existing
qmm and GDN descriptors, validates all shapes, capacities and allowed identities,
and rejects every other overlapping extent before submission. All stages use
one stream, row count and PP/TG mode. Both projections produce BF16. The input
projection's output is GDN's projection span; the output projection consumes
GDN's normalized output and group sums. Replay continues to use the lower-level
state primitive instead of replaying both projections.

The new `lie_cuda_qmm_enqueue_summed` borrows already computed group32 sums for
decode and does not rewrite them. Prefill has no sum operand. DeltaNet produces
these sums during normalization, so this avoids a redundant kernel and input
read in the output projection. It preserves the existing rounding and split-K
policy for the tested shapes (1 input slice, 8 decode output slices). This is a
removed operation, not measured full-model speedup. Fusion of output reduction
with future hyper-connection writeback is still a performance integration task.

Submission allocates no buffers, creates no threads and waits for no GPU event.
Failure stops later submissions; earlier work may remain live. Input states
remain immutable, and candidates must not be published until completion and
caller numerical/fault checks. All buffers, the prepared device descriptor and
stream retain their documented ownership/lifetimes. This adds no completed-call
semantics, new capability bit or asynchronous executor ABI promise to the
transitional provider.

## Qualification

Six native original-weight cases cover decode and prefill at **1, 7 and 33 rows**,
using synthetic activations and nonzero initial recurrent/convolution states.
The first matrix projection and final output are separately evaluated in FP32,
compared to an independent scalar FP64 GPU oracle over raw checkpoint bytes,
and required to round exactly to the BF16 values used by the complete branch.
The prefill bound is `gamma_K * sum(abs(x*w_bf16))`; decode uses a conservative
`gamma_(2K+8K/32+8) * sum(abs(x*q*s)+abs(x*b))` to cover grouped and split-K
operations, with unit roundoff `2^-24` and a tiny absolute floor. This assumes
finite, non-overflowing arithmetic as exercised here. These per-projection bounds
are distinct from the empirical DeltaNet state/output tolerances documented in
[the recurrent primitive](CUDA-GDN.md).

The independent scalar GDN front matches its saved quantities exactly; its
FP64 recurrence and normalized output pass those tolerances. Uneven chunks
produce identical projected inputs, intermediate outputs/scratch, candidate
states and final branch outputs. Repeated CUDA Graph execution is exact; original
states remain unchanged. Ordinary versus precomputed group sums also match
exactly. A final test-only diagnostic records nonzero projection amplitudes to
rule out a vacuous all-zero probe; production sources remain unchanged.

The existing 30 synthetic qmm regression cases also pass after the additive
sum-reuse entry point. Debug and ASan/UBSan CTest pass **12/12 locally and ARM64**,
with leak detection. Memcheck and racecheck cover the full 33-row branch in both
modes and report no errors/warnings. This is not full-model generation, complete
MTP rollback, quality scoring or a matched performance campaign. TensorFold's
reference remains loaded. See the [verification receipt](benchmarks/2026-10-02/dgx-gdn-block/verification.json)
for source/binary identities, all attempts, numerical values and postflight.

The loader, C17 composition and independent oracle are first-party MIT. Tensor
ordering/shapes follow the audited family `weights.py` and `forward.py`. Selected
CUDA qmm/GDN numerical ancestry and full upstream notices remain as recorded in
`third_party/tensorfold-audit.json`. No Python, ATen or Triton serving runtime is
linked into this branch.
