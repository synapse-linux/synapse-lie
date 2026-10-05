/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_MULTI_INTERNAL_H
#define LIE_CUDA_ATTN_MULTI_INTERNAL_H
#include "lie/cuda_attn_multi.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Validated descriptors only. These helpers never upload or retain loans. */
void lie_cuda_attn_multi_views(const lie_cuda_attn_multi_args *,uint32_t,
    lie_cuda_attn_prep_args *,lie_cuda_qsa_score_args *,lie_cuda_qsa_select_args *,lie_cuda_attention_args *);
lie_status lie_cuda_attn_prep_multi_enqueue(const lie_cuda_attn_multi_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_qsa_pool_multi_enqueue(const lie_cuda_attn_multi_args *,lie_error *);
lie_status lie_cuda_attention_multi_enqueue(const lie_cuda_attn_multi_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
