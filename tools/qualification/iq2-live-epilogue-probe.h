/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_LIVE_EPILOGUE_PROBE_H
#define LIE_QUALIFY_IQ2_LIVE_EPILOGUE_PROBE_H
#include "lie/qwen_routed.h"
#include "lie/qwen_iq2_commit.h"

/* Private numerical capability only; no normal model selector. Borrow the
 * original bindings/stream without allocation, synchronization or ownership. */
static inline bool lie_iq2_live_epilogue_plan(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b,
    lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if (!out || !r || r->operation != LIE_QWEN_ROUTED_IQ2_PAIR ||
        !lie_qwen_routed_plan_make(r, &p) || !p.fixed_iq2_bounds ||
        !lie_qwen_routed_bindings_valid(r, b))
        return false;
    *out = p;
    return true;
}

#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_iq2_live_epilogue64(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *, void *);
bool lie_hip_qwen_iq2_live_epilogue128(const lie_qwen_routed_request *,
                                     const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
