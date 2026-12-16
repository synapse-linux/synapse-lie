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

typedef struct {
    const void *weights, *alpha_weights, *packed_input;
    const float *coefficients, *history;
    float *qkv, *convolved, *alpha_beta;
} lie_qwen_ssm_packed_binding;

/* Native C1 target chunk common to GDN output and packed SSM input.
 * Only the input producer also needs a deferred HC ticket. */
bool lie_qwen_ssm_q2_native_chunk(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity);

/* Additional producer on the Q2 target prompt. The projection type/shape
 * check and a successful deferred ticket take are still mandatory. */
bool lie_qwen_ssm_q2_panel_scope(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity, uint32_t deferred_rows);
/* Opt-in comparison of the same first block at the release allocation.
 * The ordinary selector above always leaves this comparison disabled. */
bool lie_qwen_ssm_q2_panel_dispatch(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity, uint32_t deferred_rows,
    bool release_panel);
bool lie_qwen_ssm_packed_input_select(bool ordinary_prefill,
    uint32_t rows, uint32_t channels, uint32_t taps,
    uint32_t ssm_type, uint32_t ssm_m, uint32_t ssm_k,
    uint32_t alpha_type, uint32_t alpha_m, uint32_t alpha_k);

/* One-use F16 panel consumed by the original Q8 input projection and F16
 * alpha/beta projection. False preserves both output plans. */
bool lie_qwen_ssm_packed_plan(const lie_qwen_ssm_packed_binding *,
    lie_qwen_f16_projection_plan *ssm, lie_qwen_f16_projection_plan *alpha);
#ifdef __cplusplus
}
#endif
#endif
