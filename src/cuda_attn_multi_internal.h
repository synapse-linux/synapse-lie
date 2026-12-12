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
/* Dynamic views keep fixed QSA/chunk strides and use each actual cache extent.
 * Validated immutable storage binding only; all fields retain the same roles. */
static inline int lie_cuda_attn_multi_uses_score_storage(uint32_t capacity) {
    return capacity>2048u;
}
void lie_cuda_attn_multi_storage_views(const lie_cuda_attn_multi_storage *,uint32_t,
    lie_cuda_attn_prep_args *,lie_cuda_qsa_score_args *,lie_cuda_qsa_select_args *,lie_cuda_attention_args *);
lie_status lie_cuda_attn_prep_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_cuda_span,lie_error *);
lie_status lie_cuda_qsa_pool_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_error *);
lie_status lie_cuda_attention_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_error *);
/* Validated multi descriptor and valid used outer spans only. Additional
 * metadata/cache/table loans must be disjoint from all enclosing-stage spans.
 * Outer spans exclude the first stream's common numerical/cache operands. */
lie_status lie_cuda_attn_multi_outer_validate(const lie_cuda_attn_multi_args *,lie_cuda_span,
    const lie_cuda_span *,const uint64_t *,unsigned,lie_error *);
/* Previous deferred branch is consumed before numerical scratch reuse. Its
 * scratch aliases are allowed, but tables/positions/caches remain immutable
 * retained loans and may never alias that branch or its HOST metadata. */
lie_status lie_cuda_attn_multi_retained_validate(const lie_cuda_attn_multi_args *,lie_cuda_span,
    const lie_cuda_span *,const uint64_t *,unsigned,lie_error *);
lie_status lie_cuda_attn_multi_storage_outer_validate(const lie_cuda_attn_multi_storage *,lie_cuda_span,
    const lie_cuda_span *,const uint64_t *,unsigned,lie_error *);
lie_status lie_cuda_attn_multi_storage_retained_validate(const lie_cuda_attn_multi_storage *,lie_cuda_span,
    const lie_cuda_span *,const uint64_t *,unsigned,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
