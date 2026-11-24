/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_PROBE_BINDING_H
#define LIE_QUALIFICATION_SSM_PROBE_BINDING_H
#include "lie/qwen_f16_projection.h"

/* Shared private SSM envelope; no allocation, enqueue or model selection.
 * Every refusal leaves the caller's plan unchanged. GPU qualification may
 * cover fewer rows than this descriptor accepts. */
static inline bool lie_qualify_ssm_binding_plan(
    const void *weights,const void *input,const void *conv,const void *history,
    const void *qkv,const void *convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
  if(!weights||!input||!conv||!history||!qkv||!convolved||n>8192||
     channels!=10240||taps!=4||(uintptr_t)weights%2||(uintptr_t)input%16||
     (uintptr_t)conv%16||(uintptr_t)history%16||(uintptr_t)qkv%16||
     (uintptr_t)convolved%16)return false;
  return lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,m,k,out);
}
#endif
