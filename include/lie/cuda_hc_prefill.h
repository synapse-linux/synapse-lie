/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_PREFILL_H
#define LIE_CUDA_HC_PREFILL_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HC_PREFILL_UPMIX_ABI 1u
typedef enum {
    LIE_HC_PREFILL_ACT,LIE_HC_PREFILL_WORDS,LIE_HC_PREFILL_SCALES,LIE_HC_PREFILL_BIASES,
    LIE_HC_PREFILL_NORMED,LIE_HC_PREFILL_UP,LIE_HC_PREFILL_MIXED,LIE_HC_PREFILL_SUMS,
    LIE_HC_PREFILL_BUFFER_COUNT
} lie_cuda_hc_prefill_buffer;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams,low,store_up;
    void *stream;lie_cuda_span buffers[LIE_HC_PREFILL_BUFFER_COUNT];
} lie_cuda_hc_prefill_upmix_args;
typedef struct { uint64_t bytes[LIE_HC_PREFILL_BUFFER_COUNT]; } lie_cuda_hc_prefill_upmix_sizes;
/* Explicit original tiled words [wide/64,low/32,64,4] U32 and
 * group-major BF16 scale/bias [low/32,wide]. This is not fragment layout.
 * BF16 act/normed/up/mixed, F32 sums. Exact original32x128/eight-warp tile,
 * one ordered BF16-weight MMA chain and ordered stream mix. Complete
 * MMA-to-BF16 blocked conversion precedes gate/mix and vector group32 sums.
 * Every loan survives the caller's completed queue/drain. store_up=0 requires
 * an empty UP span; model eligibility/self-check belongs to owner.
 * This independent candidate does not enable fusion in the model executor. */
lie_status lie_cuda_hc_prefill_upmix_layout(const lie_cuda_hc_prefill_upmix_args *,lie_cuda_hc_prefill_upmix_sizes *,lie_error *);
lie_status lie_cuda_hc_prefill_upmix_validate(const lie_cuda_hc_prefill_upmix_args *,lie_cuda_span,lie_error *);
/* Checked immutable aligned U32 guard, disjoint from all borrowed spans.
 * Nonzero suppresses all reads and writes; no allocation, host wait, thread,
 * model-state publication or process-global qualification cache. Caller
 * retains stream/spans through completion, including failed submissions. */
lie_status lie_cuda_hc_prefill_upmix_guard_enqueue(const lie_cuda_hc_prefill_upmix_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
