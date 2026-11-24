/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_COMPACT_SCALES_BINDING_H
#define LIE_QUALIFY_Q8_COMPACT_SCALES_BINDING_H
#include "q8-k-row-pairs-binding.h"
typedef lie_q8_k_row_pairs_binding lie_q8_compact_scales_binding;
/* Reuse the complete established shape/format/extent/alignment/disjoint-span
 * check. This instance keeps the original one-row grid, not the pair grid. */
static inline bool lie_q8_compact_scales_bind(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!out||!lie_q8_k_row_pairs_bind(b,r,&p))return false;
    p.grid_x=r->m;
    *out=p;return true;
}
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_compact_scales(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);
int lie_qualify_q8_scale_publication(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);
#ifdef __cplusplus
}
#endif
#endif
