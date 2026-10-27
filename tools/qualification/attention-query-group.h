/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_QUERY_GROUP_H
#define LIE_QUALIFY_ATTENTION_QUERY_GROUP_H
#include "lie/qwen_attention.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private component port, not a production selector. Fixed24/2 heads,d256,
 * ratio4 and original F32 Q/gate/output with F16 K/V. No conversion or forward
 * on the host. Declared loans must remain live on the supplied ordered stream. */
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
/* One or four queries only. Native final-group ownership is retained even
 * when last_only is set. Refusal leaves the plan untouched. No allocations,
 * device access, stream wait or automatic fallback. */
bool lie_diag_attention_query_group_plan_make(const lie_diag_attention_query_group_view*,
    uint32_t queries_per_CTA,lie_diag_attention_query_group_plan*);
/* Enqueue status only; numerical/transport errors remain HIP-owned. width4
 * calls the exact retained original entry, width1 the shared-body port. */
int lie_diag_attention_query_group_submit(const lie_diag_attention_query_group_view*,
    uint32_t queries_per_CTA,void *stream);
#ifdef __cplusplus
}
#endif
#endif
