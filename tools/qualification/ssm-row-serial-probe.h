/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_ROW_SERIAL_PROBE_H
#define LIE_QUALIFICATION_SSM_ROW_SERIAL_PROBE_H
#include <stdint.h>
#include <stdbool.h>
#include "lie/qwen_f16_projection.h"

/* The private qualification envelope is narrower than the generic SSM plan.
 * Validate it before any asynchronous GPU launch; malformed fixture inputs
 * must never enqueue work against the fixture's smaller allocations. */
static inline bool lie_qualify_ssm_row_serial_binding_plan(
    const void *weights,const void *input,const void *conv,const void *history,
    const void *qkv,const void *convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *plan) {
  if(!weights||!input||!conv||!history||!qkv||!convolved||n>8192||
     channels!=10240||taps!=4||(uintptr_t)weights%2||(uintptr_t)input%16||
     (uintptr_t)conv%16||(uintptr_t)history%16||(uintptr_t)qkv%16||
     (uintptr_t)convolved%16)return false;
  return lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,m,k,plan);
}
#ifdef __cplusplus
extern "C" {
#endif
/* Private fixed-operand qualification; same borrowed spans and numerical
 * contract as the native SSM projection. Not a public model/engine API. */
bool lie_qualify_ssm_row_serial(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
