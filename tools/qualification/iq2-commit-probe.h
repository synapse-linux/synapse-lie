/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_COMMIT_PROBE_H
#define LIE_QUALIFY_IQ2_COMMIT_PROBE_H
#include "lie/qwen_routed.h"
/* Private fixed-bounds numerical capability, not a model/phase selector.
 * Borrowed original buffers and stream; no allocation, wait or ownership transfer. */
static inline bool lie_iq2_commit_bindings_valid(const lie_qwen_routed_request *r,
                                               const lie_qwen_routed_bindings *b) {
    lie_qwen_routed_plan p;
    return r && r->operation == LIE_QWEN_ROUTED_IQ2_PAIR && r->tile_rows == 128 &&
           lie_qwen_routed_plan_make(r, &p) && p.fixed_iq2_bounds &&
           lie_qwen_routed_bindings_valid(r, b);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_routed_iq2_direct_commit(const lie_qwen_routed_request *,
                                         const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
