/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QMM_H
#define LIE_CUDA_QMM_H
#include "lie/executor.h"
#include "lie/kernel_setup.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Selected CUDA numerical port, not a model executor. No CUDA/C++ types leak
 * into C clients. All allocations and the non-default stream belong to the
 * caller's current CUDA device. Calls enqueue; success is NOT completion.
 * One device owner keeps buffers/stream alive through an event or stream drain,
 * including on a failed/partially submitted call. No allocation or CPU fallback. */
#define LIE_CUDA_QMM_ABI 1u
/* Original v0.6.1 prefill launch variants 0..11; tile0 remains the default.
 * Decode still requires tile0. This expands values, not structure layouts. */
#define LIE_CUDA_QMM_PREFILL_TILE_COUNT 12u
typedef enum { LIE_CUDA_QMM_DECODE=0, LIE_CUDA_QMM_PREFILL=1 } lie_cuda_qmm_mode;
typedef struct { void *data; uint64_t bytes; } lie_cuda_span;
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t m, n, k, input_stride, mode, output_f32, tile;
    void *stream;
    lie_cuda_span x, words, scales, biases, sums, output;
    /* Optional loan from the same pinned backend/context as stream. Matching
     * hits add no SDK setup call. NULL retains the standalone per-call setup.
     * Every source consumer must rebuild the extended ABI1 layout together. */
    lie_kernel_setup *kernel_setup;
    /* Decode-only F32 [split_k,m,n] loan for ordinary 16/32-slice shapes.
     * The caller owns it until the stream drains. Unused for prefill, cluster
     * shapes and the explicit partial API (whose slices live in output). */
    lie_cuda_span partials;
} lie_cuda_qmm_args;
typedef struct {
    uint32_t padded_n, split_k, row_tile;
    uint64_t input_bytes, words_bytes, parameter_bytes, sums_bytes, output_bytes;
    uint64_t partials_bytes;
} lie_cuda_qmm_sizes;
/* C17 shape/buffer validation: no CUDA calls and no device dereference.
 * Decode uses group32 sums and the reference's shape-only split-K policy.
 * 2/4/8 slices use clusters; 16/32 slices use the caller's partials loan and
 * an ordered reduction. Prefill uses BF16-rounded weights and its own math. */
lie_status lie_cuda_qmm_plan(const lie_cuda_qmm_args *, lie_cuda_qmm_sizes *, lie_error *);
lie_status lie_cuda_qmm_validate(const lie_cuda_qmm_args *, lie_cuda_qmm_sizes *, lie_error *);
lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *, lie_error *);
/* Decode variant borrowing precomputed F32 group32 sums from an upstream
 * stage. It never rewrites sums; their values/row identity are caller-owned.
 * Prefill has no sums operand and otherwise behaves identically to enqueue. */
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *, lie_error *);
/* Additive guard for a projection borrowing upstream sums. Immutable device
 * U32[1], aligned4/disjoint from all used spans. Nonzero suppresses all operand
 * reads and output writes, including every split-K cluster block. The upstream
 * owner retains/inspects status; this entry does not reset or overwrite it. */
lie_status lie_cuda_qmm_guard_validate(const lie_cuda_qmm_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *,lie_cuda_span,lie_error *);
/* Same guard, with group sums produced from input for decode. A nonzero guard
 * protects the sum producer too and leaves its destination untouched. */
lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *,lie_cuda_span,lie_error *);
/* Decode-only F32 partials [parts,m,n], borrowing precomputed group sums.
 * parts is an explicit power of two <=32 dividing k/32. No cross-slice sum or
 * BF16 rounding: the downstream fused consumer owns those operations. */
lie_status lie_cuda_qmm_partials_validate(const lie_cuda_qmm_args *,uint32_t parts,lie_cuda_qmm_sizes *,lie_error *);
lie_status lie_cuda_qmm_partials_enqueue(const lie_cuda_qmm_args *,uint32_t parts,lie_error *);
/* Guarded explicit-partial decode: the same immutable guard also protects
 * every output slice, including parts beyond ordinary split-K. */
lie_status lie_cuda_qmm_partials_guard_validate(const lie_cuda_qmm_args *,uint32_t parts,lie_cuda_span,lie_error *);
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *,uint32_t parts,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
