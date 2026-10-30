/* SPDX-License-Identifier: MIT */
/* Historical tap-cache entry keeps the common C17 qualification envelope. */
#include "lie/qwen_ssm_tap_cache.h"
#include "lie/qwen_ssm_component.h"

bool lie_qwen_ssm_tap_cache_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    return lie_qwen_ssm_prefill_component_plan(qualified,tile128,weights,input,
        coefficients,history,qkv,convolved,rows,m,k,channels,taps,out);
}
