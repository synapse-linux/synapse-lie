/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_PAIRED_WAVE_PROBE_H
#define LIE_QUALIFY_IQ2_PAIRED_WAVE_PROBE_H
#include "lie/qwen_routed.h"
#include "lie/qwen_iq2_commit.h"

/* Private exact-shape numerical capability. Same64 output features per CTA;
 * four wave32 groups own both projections rather than eight owning one each.
 * No normal/model selector, allocation, synchronization or buffer ownership. */
static inline bool lie_iq2_paired_wave_plan(
    const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b,
    lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if (!out || !r || r->operation != LIE_QWEN_ROUTED_IQ2_PAIR ||
        !lie_qwen_routed_plan_make(r,&p) || !p.fixed_iq2_bounds ||
        !lie_qwen_routed_bindings_valid(r,b))
        return false;
    p.grid.threads=128;
    *out=p;
    return true;
}

#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_iq2_paired_wave64(const lie_qwen_routed_request *,
                                  const lie_qwen_routed_bindings *, void *);
bool lie_hip_qwen_iq2_paired_wave128(const lie_qwen_routed_request *,
                                   const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
