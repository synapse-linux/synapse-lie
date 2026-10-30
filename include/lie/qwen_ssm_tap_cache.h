/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_TAP_CACHE_H
#define LIE_QWEN_SSM_TAP_CACHE_H
#include "lie/qwen_f16_projection.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private measured envelope. Opaque borrowed spans are never dereferenced;
 * rejection leaves out unchanged and retains the normal numerical route. */
bool lie_qwen_ssm_tap_cache_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out);
#ifdef __cplusplus
}
#endif
#endif
