/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_WIDE_PROBE_H
#define LIE_QUALIFY_IQ2_FEATURE_WIDE_PROBE_H
#include "iq2-paired-wave-probe.h"
/* Private source-shape capability only. Borrowed spans still require the
 * numerical qualifier's lifetime/range gate before any launch. No model
 * admission, allocations, synchronization or precision change. */
static inline bool lie_iq2_feature_wide_plan(
    const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,
    lie_qwen_routed_plan *out) {
    lie_qwen_routed_plan p;
    if(!out || !lie_iq2_paired_wave_plan(r,b,&p) || p.grid.x!=10 ||
       p.grid.threads!=128)return false;
    p.grid.x/=2;
    p.grid.threads=256;
    *out=p;return true;
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_iq2_feature_wide64(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,void *);
bool lie_hip_qwen_iq2_feature_wide128(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,void *);
#ifdef __cplusplus
}
#endif
#endif
