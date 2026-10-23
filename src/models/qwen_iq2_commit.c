/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
static bool shape(const lie_qwen_routed_request *r, lie_qwen_routed_plan *p) {
    return r && r->operation == LIE_QWEN_ROUTED_IQ2_PAIR && r->tile_rows == 128 &&
           lie_qwen_routed_plan_make(r, p) && p->fixed_iq2_bounds;
}
bool lie_qwen_iq2_commit_select(const lie_qwen_iq2_commit_request *r) {
    lie_qwen_routed_plan p;
    return r && r->enabled && r->qualified_target && r->ordinary_prefill &&
           r->tokens == 2048 && r->experts == 512 && r->used == 10 &&
           shape(&r->routed, &p);
}
bool lie_qwen_iq2_commit_plan(const lie_qwen_routed_request *r,
                             const lie_qwen_routed_bindings *b, lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if (!out || !shape(r, &p) || !lie_qwen_routed_bindings_valid(r, b))
        return false;
    *out = p;
    return true;
}
