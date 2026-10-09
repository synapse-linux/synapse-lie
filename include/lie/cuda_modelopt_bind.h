/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_BIND_H
#define LIE_CUDA_MODELOPT_BIND_H
#include "lie/cuda_modelopt_compute.h"
#include "lie/cuda_modelopt_scratch.h"
#include "lie/cuda_qwen_buffers.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_MODELOPT_HC_ATTENTION=0,
    LIE_MODELOPT_HC_MLP=1,
    LIE_MODELOPT_HC_MIXER=2
} lie_cuda_modelopt_hc_role;
/* Borrowed views must remain live through completion. These constructors
 * submit no work and bind no HTTP/benchmark state. Scratch and base buffers
 * must be on the same creator queue and cover the same mode and row window. */
lie_status lie_cuda_modelopt_bind_embedding(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_embedding_weights *,uint32_t rows,
    lie_cuda_modelopt_embedding_args *,lie_error *);
/* h is the exact readout input: base h for a decoder HC, or the selected
 * final streams for the mixer. pss is the original state PSS buffer. */
lie_status lie_cuda_modelopt_bind_hc(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_cuda_qwen_modelopt_hc_weights *,
    uint32_t rows,lie_cuda_modelopt_hc_role,lie_cuda_span h,
    lie_cuda_span pss,float epsilon,lie_cuda_modelopt_hc_args *,lie_error *);
/* Constructs finish with pending=NULL for lie_cuda_modelopt_compute; its
 * final pending is derived from the last layer by compute_validate/enqueue.
 * For standalone finish the caller supplies the actual pending and validates
 * before submission. Multi-end DEVICE I64 indices are staged separately. */
lie_status lie_cuda_modelopt_bind_finish(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_cuda_qwen_modelopt_tail_weights *,
    uint32_t rows,uint32_t end_count,uint32_t last,uint32_t logits,float epsilon,
    lie_cuda_modelopt_finish_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
