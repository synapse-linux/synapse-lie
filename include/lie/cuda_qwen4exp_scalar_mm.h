/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_SCALAR_MM_H
#define LIE_CUDA_QWEN4EXP_SCALAR_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI 2u
/* Original F16/F32 weights and BF16 activations. Wide K64-aligned projections
 * use Spark-derived Tensor Core tiles, with transient BF16 components that
 * retain source precision. BM16/BM128 form components in lane registers with
 * swizzled activation staging. Wide N>=128 prefill uses 128x128/eight-warp
 * tiles with K32 original-source stages; other eligible shapes retain N64.
 * Each warp reuses weight fragments across its M16 tiles, with L2 row bands.
 * The split-K policy, per-N64 exceptional source-FMA fallback boundary and
 * final rounding are independent of wide tile selection.
 * Eligible BM16 with 2..8 K slices uses ordered cluster reduction, leaving the
 * required partial loan untouched; other shapes retain buffered reduction.
 * Narrow/K64-irregular shapes use the scalar kernel;
 * unaligned loans use synchronous Tensor Core staging.
 * The historical scalar_mm API name is retained. No weights are repacked or
 * persistently cast, and no allocation or host synchronization occurs here. */
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t m, n, k, input_stride, weight_type, output_f32;
    void *stream;
    lie_cuda_span x, weights, output, partials;
} lie_cuda_qwen4exp_scalar_mm_args;
typedef struct {
    uint64_t input_bytes, weight_bytes, output_bytes, partial_bytes;
    uint32_t grid_m, grid_n, block_m, block_n, split_k;
} lie_cuda_qwen4exp_scalar_mm_sizes;
/* Optional F32 cross-CTA split-K loan. Supplied scratch must remain alive until
 * stream completion. With no loan, the projection uses one K slice. */
lie_status lie_cuda_qwen4exp_scalar_mm_partial_bytes(
    uint32_t m, uint32_t n, uint32_t k, uint64_t *, uint32_t *, lie_error *);
lie_status lie_cuda_qwen4exp_scalar_mm_plan(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_cuda_qwen4exp_scalar_mm_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_scalar_mm_validate(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_cuda_qwen4exp_scalar_mm_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);
/* Shared gate, 2..8 decode rows. One independent singleton-order
 * four-warp reduction per row, original F32 weights, BF16 input. */
lie_status lie_cuda_qwen4exp_scalar_mm_shared_gate_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);
/* Optional Spark N4/K10240 original-F16 HC injection. One warp reuses
 * each BF16 input element across the four F32 outputs. The shared caller
 * selects prefill. The entry point validates loans and performs no waits. */
lie_status lie_cuda_qwen4exp_scalar_mm_n4_input_reuse_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);
/* Imported DS4 dot/matvec_rows and F16 split for M1..8. Caller owns phase;
 * source weights stay original, BF16 input/output boundaries remain explicit.
 * The conservative partial loan is validated but unused. No allocation/wait. */
lie_status lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
/* Direct DS4 matrix_tc prefill candidate: four TF32 component products,
 * separate correction sums, K256 accumulation boundaries. Original F16/F32
 * weights, BF16 input, stride and both output types. Existing ABI/loan checks
 * apply; scratch remains untouched. No allocation or synchronization.
 * Selection requires the internal qualification build, not a user option. */
lie_status lie_cuda_qwen4exp_scalar_mm_ds4_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
/* Exact decode-only M1..8/N4/K10240 F16-weight/F32-output route. Each CTA
 * serves one input row and one output column with the scalar reduction order.
 * The caller owns phase selection. */
lie_status lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);
/* DS4 Spark vector-load/eight-warp N4 decode. Same original F16 weights and
 * BF16 input, with upstream's K traversal and ordered eight-part reduction.
 * Reduction reassociation can change F32 bits; bitwise token identity is not
 * its quality criterion. Misaligned loans retain the exact scalar route. */
lie_status lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
