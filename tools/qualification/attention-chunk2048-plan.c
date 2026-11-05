/* SPDX-License-Identifier: MIT */
#include "attention-chunk2048.h"

int lie_diag_attention_chunk2048_plan_make(
        const lie_diag_attention_query_group_view *view,
        lie_diag_attention_query_group_plan *out) {
    if (!out) return -1;
    /* Validate into the actual caller's destination. The shared C17 owner
     * rejects overlap with the descriptor, outputs and every borrowed input. */
    if (!lie_diag_attention_query_group_plan_make(view, 4, out)) return -1;
    return view->rows == 2048 && !view->last_only &&
           out->native.first_query_group == 0;
}
