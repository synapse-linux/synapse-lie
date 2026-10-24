/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
bool lie_qwen_iq2_commit_enabled(bool qualified_default, const char *override) {
    return override ? override[0] == '1' && override[1] == '\0' : qualified_default;
}
static bool shape(const lie_qwen_routed_request *r, lie_qwen_routed_plan *p,
                  uint32_t tile_rows) {
    return r && r->operation == LIE_QWEN_ROUTED_IQ2_PAIR && r->tile_rows == tile_rows &&
           lie_qwen_routed_plan_make(r, p) && p->fixed_iq2_bounds;
}
static bool select_width(const lie_qwen_iq2_commit_request *r, uint32_t tile_rows) {
    lie_qwen_routed_plan p;
    return r && r->enabled && r->qualified_target && r->ordinary_prefill &&
           r->tokens == 2048 && r->experts == 512 && r->used == 10 &&
           shape(&r->routed, &p, tile_rows);
}
bool lie_qwen_iq2_commit_select(const lie_qwen_iq2_commit_request *r) {
    return select_width(r, 128);
}
bool lie_qwen_iq2_narrow_commit_select(const lie_qwen_iq2_commit_request *r) {
    return select_width(r, 64);
}
bool lie_qwen_iq2_commit_context_allowed(
    const lie_qwen_iq2_commit_context_scope *s, uint32_t prefix,
    uint32_t rows, uint32_t capacity) {
    if (!s || !s->minimum_tokens || s->minimum_tokens > s->maximum_tokens ||
        !rows || !capacity || prefix > capacity || rows > capacity - prefix)
        return false;
    const uint32_t frontier = prefix + rows;
    return frontier >= s->minimum_tokens && frontier <= s->maximum_tokens;
}
static bool plan_width(const lie_qwen_routed_request *r,
                       const lie_qwen_routed_bindings *b,
                       lie_qwen_routed_plan *out, uint32_t tile_rows) {
    lie_qwen_routed_plan p;
    if (!out || !shape(r, &p, tile_rows) || !lie_qwen_routed_bindings_valid(r, b))
        return false;
    *out = p;
    return true;
}
bool lie_qwen_iq2_commit_plan(const lie_qwen_routed_request *r,
                             const lie_qwen_routed_bindings *b, lie_qwen_routed_plan *out) {
    return plan_width(r, b, out, 128);
}
bool lie_qwen_iq2_narrow_commit_plan(const lie_qwen_routed_request *r,
                                    const lie_qwen_routed_bindings *b,
                                    lie_qwen_routed_plan *out) {
    return plan_width(r, b, out, 64);
}
