/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_VIEW_H
#define LIE_QWEN_ATTENTION_VIEW_H
#include "lie/qwen_attention.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed host descriptors for F32 Q/gate/output and F16 KV. The historical
 * typedef names preserve the ABI of the qualified private object. New owners
 * use the aliases below; there is one field definition and one C17 validator.
 * Descriptors are consumed synchronously; buffers remain live on the supplied
 * ordered GPU stream until their existing owner retires the work. */
typedef struct {
    const float *q,*gate;
    const void *k,*v;
    const uint32_t *mask;
    float *out;
    size_t q_bytes,gate_bytes,k_bytes,v_bytes,mask_bytes,out_bytes;
    uint32_t rows,start_pos,mask_words;
    bool last_only;
} lie_diag_attention_query_group_view;
typedef struct {
    lie_qwen_attention_plan native;
    uint32_t queries_per_CTA,first_output_row,output_rows;
} lie_diag_attention_query_group_plan;
typedef lie_diag_attention_query_group_view lie_qwen_attention_view;
typedef lie_diag_attention_query_group_plan lie_qwen_attention_view_plan;
/* Scoped to the qualified native geometry:24/2 heads,d256,ratio4,1..2048rows,
 * visible end<=262144,one/four queries. This validates borrowed extents and
 * disjoint outputs; it does not select a production variant or inspect GPU
 * memory. Refusal leaves the output plan untouched. No allocation or wait. */
bool lie_qwen_attention_view_plan_make(const lie_qwen_attention_view*,
    uint32_t queries_per_CTA,lie_qwen_attention_view_plan*);
/* Dense first-chunk V transposition borrows a disjoint 2 MiB span. */
bool lie_qwen_attention_packed_v_plan(const lie_qwen_attention_view*, void *scratch,
    size_t scratch_bytes, lie_qwen_attention_plan*);
#ifdef __cplusplus
}
#endif
#endif
