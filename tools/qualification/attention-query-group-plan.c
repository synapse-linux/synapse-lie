/* SPDX-License-Identifier: MIT */
/* Retained private entry forwards to the one shared C17 loan/geometry owner. */
#include "attention-query-group.h"
bool lie_diag_attention_query_group_plan_make(const lie_diag_attention_query_group_view *v,
        uint32_t width,lie_diag_attention_query_group_plan *out) {
    return lie_qwen_attention_view_plan_make(v,width,out);
}
