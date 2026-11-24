/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_Q8_TAP_CACHE_PROBE_H
#define LIE_QUALIFICATION_SSM_Q8_TAP_CACHE_PROBE_H
#include "ssm-probe-graph.h"
#include "ssm-q8-address.h"

/* Both arms require non-overlapping spans: convolution coefficients stay
 * immutable while the complete operator writes QKV and convolved outputs. */
static inline bool lie_qualify_ssm_q8_tap_cache_plan(
    const void *w,const void *x,const void *cw,const void *h,
    const void *q,const void *c,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
  const lie_scm_binding b={w,x,cw,h,q,c,n};
  if (!out || !lie_ssm_q8_source_span(w,LIE_SSM_Q8_BYTES) || !lie_scm_valid(&b))
    return false;
  return lie_qualify_ssm_binding_plan(w,x,cw,h,q,c,n,m,k,channels,taps,out);
}

#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SSM_TAP_DECLARE(name) \
bool name(const void *,const void *,const float *,const float *,float *,float *, \
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *)
LIE_SSM_TAP_DECLARE(lie_qualify_ssm_q8_tap_cache_parent);
LIE_SSM_TAP_DECLARE(lie_qualify_ssm_q8_tap_cache_candidate);
#undef LIE_SSM_TAP_DECLARE
#ifdef __cplusplus
}
#endif
#endif
