/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_TOKEN_REUSE_PROBE_H
#define LIE_QUALIFICATION_SSM_TOKEN_REUSE_PROBE_H
#include <stdbool.h>
#include <stdint.h>
#include "lie/qwen_f16_projection.h"

/* Private fixed-operand scope. The real SSM shape, alignment and native
 * boundary/history geometry are validated before any asynchronous launch.
 * No production route, scratch allocation or borrowed-buffer owner changes. */
static inline bool lie_qualify_ssm_token_reuse_binding_plan(
    const void *weights,const void *input,const void *conv,const void *history,
    const void *qkv,const void *convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
  lie_qwen_f16_projection_plan plan;
  if(!out||!weights||!input||!conv||!history||!qkv||!convolved||n>8192||
     channels!=10240||taps!=4||(uintptr_t)weights%2||(uintptr_t)input%16||
     (uintptr_t)conv%16||(uintptr_t)history%16||(uintptr_t)qkv%16||
     (uintptr_t)convolved%16||!lie_qwen_f16_projection_plan_make(
       LIE_QWEN_F16_SSM,n,m,k,&plan))return false;
  plan.grid_x=n/256+(n%256!=0);
  plan.threads=512;
  *out=plan;
  return true;
}
#ifdef __cplusplus
extern "C" {
#endif
/* Same Q8_0 reconstruction, F16 inputs, ordered K16/F32 accumulation and
 * four-tap convolution as the selected SSM. Qualification caller only. */
bool lie_qualify_ssm_token_reuse(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
