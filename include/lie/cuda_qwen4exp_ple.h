/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_PLE_H
#define LIE_CUDA_QWEN4EXP_PLE_H
#include "lie/cuda_ple.h"
#include "lie/cuda_qwen4exp_linear.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_PLE_ABI 2u
typedef struct {
    uint32_t abi_version,struct_bytes,keep;
    lie_cuda_qwen4exp_tensor_view key_weight,value_weight;
    /* Reuses LIE's BF16 row embed, PLE gate and dilated convolution operators.
     * WORDS points at gathered BF16 rows, not the full SSD table. key/value
     * QMM fields must be zeroed; Antirez Q8_0 projections use the dense path. */
    lie_cuda_ple_args ple;
    lie_cuda_span tail_candidate;
    lie_cuda_span q8_partials;
} lie_cuda_qwen4exp_ple_args;
typedef struct {
    uint64_t key_weight_bytes,value_weight_bytes,input_bytes;
    uint64_t tail_candidate_bytes;
    lie_cuda_ple_sizes ple;
} lie_cuda_qwen4exp_ple_sizes;

/* MultiDecoder PLE composition over a contiguous row cohort. Expensive table
 * embedding, Q8 projections and gate run once for all rows; convolution and
 * accepted-tail materialization run per segment so every request keeps its
 * own recurrent tail, accepted prefix and sticky status. Segment row ranges
 * are ordered, disjoint and cover the complete layer row extent. */
#define LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI 1u
#define LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SEGMENTS 16u
typedef struct {
    uint32_t row_offset,rows,keep,reserved;
    lie_cuda_span tail,candidate,status;
} lie_cuda_qwen4exp_ple_cohort_segment;
typedef struct {
    uint32_t abi_version,struct_bytes,segment_count,reserved;
    const lie_cuda_qwen4exp_ple_cohort_segment *segments;
    lie_cuda_qwen4exp_ple_args layer;
} lie_cuda_qwen4exp_ple_cohort_args;

/* Full TensorFold PLE subgraph over original BF16 table rows and Q8_0 key/value
 * matrices: embedding -> guarded direct projections -> gate -> conv/residual
 * -> candidate tail. Caller supplies F32 cscale norm arrays, BF16 convolution
 * weights, device buffers and stream. The upstream status is initialized to
 * zero by the caller. H/OUT alias exactly for the original in-place residual
 * update. The candidate tail is separate until state commit.
 * All work is ordered on one stream; inspect ple.STATUS before publication. */
lie_status lie_cuda_qwen4exp_ple_validate(const lie_cuda_qwen4exp_ple_args *,
    lie_cuda_qwen4exp_ple_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_ple_enqueue(const lie_cuda_qwen4exp_ple_args *,lie_error *);
lie_status lie_cuda_qwen4exp_ple_cohort_validate(const lie_cuda_qwen4exp_ple_cohort_args *,
    lie_cuda_qwen4exp_ple_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_ple_cohort_enqueue(const lie_cuda_qwen4exp_ple_cohort_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
