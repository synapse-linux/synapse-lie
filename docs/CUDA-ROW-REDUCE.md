<!-- SPDX-License-Identifier: MIT -->
# Original F32 candidate reductions as a standalone numerical component

Additive LSE-only and max/first-index C17 entries now preserve separate
original operators. Engine.sample_draft uses LSE BEFORE selection, while the
existing collective _picks retains its combined ten-stage order. Actual HOST
dispatch/fault/loan controls pass; numerical CUDA source remains unchanged and
new GPU arithmetic is unqualified. [Initial producer](CUDA-INITIAL-PACKET.md).

Current selected CUDA source now uses the complete mechanically preserved
original ReduceOp shared with BF16/F64/I64 reductions. F32 public layouts and
ten stages remain unchanged; prior private row_reduce.cuh is unselected.
Debug12/sanitizer12 and960 original F32 HOST configurations pass; current CUDA
compilation/arithmetic remains open. [Current scope](CUDA-REDUCE.md).
The earlier qualification below retains its recorded source scope.

The [prepared collective packet producer](CUDA-DRAFT-PACKET.md) now selects
this component in C17 source, with HOST wiring/sanitizer qualification. Actual
CUDA arithmetic/vendor equivalence remain open. The standalone qualification
and source identity below remain those of the original component checkpoint.

`cuda_row_reduce.h` adds a borrowed-span ABI1 component for original `_picks`
row maximum/first index and full-row logsumexp. The C17 planner and submission
owner are independent of HTTP, Qwen weights, draft policy and benchmark clients.
Selected CUDA templates translate the recorded PyTorch base source at
`9186a08b2c12b534aa935ca92e3f94834939c06a`; no ATen/Torch runtime is linked.
Original BSD3 notices and exact independently fetched upstream bytes remain in
`third_party/pytorch-9186a08b2c-candidates/` with URL/size/SHA inventory.

## Original sequence and precision

Input is contiguous F32 `[cohort_rows, vocabulary]` with an aligned base. The
preceding BF16 conversion and selection/packing of active rows belong to the
candidate producer. Row alignment therefore varies with vocabulary and packed
cohort position, exactly as in the original materialized tensor.

The C17 owner submits ten separate stages, retaining original temporary dtypes:

1. Float32 maximum plus first-column I64 index, with original NaN/tie comparison.
2. Independent float32 `amax`, with its separate equal-value/NaN behavior.
3. Float32 absolute value of `amax`.
4. Boolean equality of that temporary with infinity.
5. Masked fill of `amax` with zero.
6. Float32 subtraction from every input row element.
7. In-place float32 `std::exp`, as original `UnaryOpsKernel.cu`.
8. Float32 row sum of those exponentials.
9. In-place float32 `::log`, as original `UnaryLogKernels.cu`.
10. Float32 addition of masked `amax`.

The original four thread accumulators, 16-byte vectorized head/body/tail
handling, block dimensions and CTA split are preserved in translated source.
Initial block reduction uses X then Y; the final last-CTA fold uses Y then X.
Global staging fences, counter increments and three counter resets retain the
original ordering. Singleton vocabulary dimensions coalesce into outputs;
their original output-vector width and launch bound remain explicit.
No fused infinity mask, alternative online logsumexp or reuse of the indexed
maximum replaces the original sequence.

## Planning, submission and reactive ownership

Planning accepts one to 16 rows and positive vocabulary widths whose actual
F32 byte offsets fit original 32-bit TensorIterator indexing. Other widths
return an explicit refusal; there is no hidden 64-bit splitting or CPU fallback.
SM count and maximum threads per SM are caller-recorded actual device attributes,
rather than an implicit GB10 assumption. Plans include aligned `amax`, abs,
boolean mask, exponentials, largest-pair CTA staging and semaphore scratch.

Input, workspace, three output spans and immutable U32 guard have checked
alignment/extents and disjoint used ranges. Invalid descriptors leave output
plans unchanged and submit nothing. Nonzero guard suppresses kernel operands
and outputs. Success means enqueued; the caller retains all loans through its
existing completion frontier, also after partial failure. No allocation,
readback, event, worker, explicit synchronization, RNG or accepted State update
is introduced by this component.

## Current qualification and remaining producer work

Six focused Debug and ASan/UBSan/LeakSanitizer CTests pass: the new C17
planner/dispatcher plus existing original draft and collective AR/MTP owners.
The new fixture checks refusal without submission, ten-stage ordering, three
global counter resets, every numerical enqueue failure and every reset failure
using inert endpoints. It executes no neural arithmetic.

All 960 HOST geometry cases match **unchanged original** `ReduceConfig`,
`setReduceConfig`, `get_output_vec_size`, TensorIterator coalescing and reduced
dimension selectors compiled over inert metadata. Cases cover 1..16 rows,
20 vocabulary widths (including 79,591 and 248,320), and three declared device
attribute pairs. Those declared pairs are fixtures, not new hardware readings.
The initial original fixture aborts because it models a singleton reduction
without TensorIterator coalescing; its source/binary and actual exit1 remain.
The corrected fixture executes the original coalescing methods themselves.
[Source-bound verification](benchmarks/2026-10-06/row-reduce/verification.json).

CUDA source has **not** been SDK-compiled or executed on the GPU. Original
installed NVIDIA-vendor binary/header equivalence and GPU math/NaN/signed-zero
qualification remain gates. This standalone module is not yet selected by the
collective draft path. Original radix top-k, selected-row BF16/F32 packing,
packet concatenation and one D2H frontier must still join it before the existing
draft completion; current bench requests remain AR. Speculative acceptance,
copy-index/single-engine branches, synthetic warmup/cuts, prefix/pressure and
full State/logit/sampling/performance qualification remain required.
