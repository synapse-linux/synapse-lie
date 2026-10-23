/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_NARROW_COMMIT_H
#define LIE_QUALIFY_IQ2_NARROW_COMMIT_H
#include "lie/qwen_routed.h"
/* Separate private numerical capability. Wide component/model qualification
 * does not admit this BN64 instance or alter the shared BN128 selector. */
static inline bool lie_iq2_narrow_commit_plan(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if (!out || !r || r->operation != LIE_QWEN_ROUTED_IQ2_PAIR ||
        r->tile_rows != 64 || !lie_qwen_routed_plan_make(r, &p) ||
        !p.fixed_iq2_bounds || !lie_qwen_routed_bindings_valid(r, b))
        return false;
    *out = p;
    return true;
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_routed_iq2_narrow_commit(const lie_qwen_routed_request *,
                                         const lie_qwen_routed_bindings *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
