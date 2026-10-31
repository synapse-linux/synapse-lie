/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_COMPONENT_H
#define LIE_QWEN_SSM_COMPONENT_H
#include "lie/qwen_f16_projection.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared exact measured prefill envelope for normal and diagnostic delivery.
 * Opaque borrowed spans are never dereferenced;
 * rejection leaves out unchanged and retains the normal numerical route. */
bool lie_qwen_ssm_prefill_component_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out);
/* Same C17 eligibility owner, with an explicit qualified layout route.
 * Refusal retains the existing buffer/native route and leaves out intact. */
bool lie_qwen_ssm_lds_layout_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out);
/* Qualified fixed-grid traversal over the same exact prefill/span envelope.
 * Other shapes, tails and alternate routes retain the existing fallback. */
bool lie_qwen_ssm_grid4_fixed_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out);
#ifdef __cplusplus
}
#endif
#endif
