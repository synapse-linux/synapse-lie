/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_Q8_TILE128_PROBE_H
#define LIE_QUALIFICATION_SSM_Q8_TILE128_PROBE_H
#include "ssm-probe-binding.h"
#include "ssm-q8-address.h"

/* Numerical qualification only; no production dispatch or allocation. */
static inline bool lie_qualify_ssm_q8_tile128_plan(bool candidate,
    const void *w,const void *x,const void *cw,const void *h,
    const void *q,const void *c,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
  lie_qwen_f16_projection_plan p;
  if (!out || !lie_ssm_q8_source_span(w,LIE_SSM_Q8_BYTES) ||
      !lie_qualify_ssm_binding_plan(w,x,cw,h,q,c,n,m,k,channels,taps,&p))
    return false;
  if (candidate) p.grid_y=m/128;
  *out=p;
  return true;
}

#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SSM_TILE128_DECLARE(name) \
bool name(const void *,const void *,const float *,const float *,float *,float *, \
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *)
LIE_SSM_TILE128_DECLARE(lie_qualify_ssm_q8_tile128_parent);
LIE_SSM_TILE128_DECLARE(lie_qualify_ssm_q8_tile128_candidate);
#undef LIE_SSM_TILE128_DECLARE
#ifdef __cplusplus
}
#endif
#endif
