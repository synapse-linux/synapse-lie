/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAG_ATTENTION_CHUNK2048_H
#define LIE_DIAG_ATTENTION_CHUNK2048_H
#include "attention-query-group.h"
#ifdef __cplusplus
extern "C" {
#endif
/* -1 refuses before enqueue, 0 selects the unchanged tagged entry, 1 the
 * complete-chunk specialization. Refusal preserves the destination plan.
 * This component view does not establish a production semantic phase. */
int lie_diag_attention_chunk2048_plan_make(
    const lie_diag_attention_query_group_view*, lie_diag_attention_query_group_plan*);
int lie_diag_attention_chunk2048_submit(const lie_diag_attention_query_group_view*, void*);
#ifdef __cplusplus
}
#endif
#endif
