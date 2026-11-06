/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_FEATURE64_PLAN_H
#define LIE_QUALIFY_Q2_FEATURE64_PLAN_H
#include "lie/qwen_routed.h"
#include <stdint.h>

/* Private BM64/BN48 plan. The native descriptor order, token tile, formats,
 * original bytes and output contract are unchanged. No production eligibility
 * or default is added. GPU pointers are borrowed, never read on the host. */
static inline bool lie_q2_feature64_plan_make(const lie_qwen_routed_request *r,
                                             const lie_qwen_routed_bindings *b,
                                             lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if (!r || !b || !out ||
        !lie_qwen_routed_q2_down_diagnostic_eligible(r) ||
        !lie_qwen_routed_plan_make(r, &p) ||
        !lie_qwen_routed_bindings_valid(r, b) ||
        b->rows_in != b->rows_out || b->up || b->swiglu_gate || b->output ||
        (uintptr_t)b->weights % 4 || (uintptr_t)b->input % 16 ||
        (uintptr_t)b->tiles % 4 || (uintptr_t)b->bounds % 4 ||
        (uintptr_t)b->rows_out % 4 || (uintptr_t)b->inverse % 4 ||
        (uintptr_t)b->output_half % 2)
        return false;
    p.grid.x = 40;
    p.grid.threads = 128;
    *out = p;
    return true;
}
#endif
