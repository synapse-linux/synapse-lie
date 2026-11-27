/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_Q4_RESIDUAL_H
#define LIE_QWEN_HC_Q4_RESIDUAL_H
#include "lie/qwen_hc_q8_norm_view.h"
#include "lie/qwen_hc_state.h"

#ifndef LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
#define LIE_QWEN_HC_Q4_RESIDUAL_ENABLED 0
#endif

/* Borrowed by one ordinary prefill layer on the executor stream. While
 * pending, the FFN reduction must leave the original attention row intact. */
typedef struct {
    lie_qwen_hqv_span weights;
    const void *panel;
    bool pending;
    /* Layout of the adjacent F16 loan when pending is true. */
    bool panel32_input;
    /* The checked FFN consumers read the published F16 and tiled Q8. */
    bool packed_mix_only;
} lie_qwen_hc_q4_residual;

static inline bool lie_qwen_hc_q4_residual_view_valid(
        const lie_qwen_hqv_binding *view, const lie_qwen_hc_q4_residual *state) {
    if (!view || view->rows != 2048 || !state || !state->panel ||
        (uintptr_t)state->panel % 16 || !lie_qwen_hqv_valid(view))
        return false;
    const size_t bytes = (size_t)view->rows * 4 * sizeof(float);
    const size_t panel_bytes = 10240u * 320u * sizeof(uint16_t);
    const uintptr_t packed = (uintptr_t)state->panel;
    const uintptr_t p = (uintptr_t)state->weights.data;
    if (!p || p % 16 || state->weights.bytes != bytes || p > UINTPTR_MAX - bytes ||
        packed > UINTPTR_MAX - panel_bytes || (p < packed + panel_bytes && packed < p + bytes))
        return false;
    for (unsigned i = 0; i < LIE_QWEN_HQV_COUNT; ++i) {
        const uintptr_t q = (uintptr_t)view->span[i].data;
        const size_t n = view->span[i].bytes;
        if (q > UINTPTR_MAX - n || (p < q + n && q < p + bytes) ||
            (packed < q + n && q < packed + panel_bytes))
            return false;
    }
    return true;
}

#ifdef __cplusplus
extern "C" {
#endif

bool lie_hip_qwen_hc_q4_residual_produce(const lie_qwen_hqv_binding *,
    const lie_qwen_hc_q4_residual *, float eps, void *stream);
bool lie_hip_qwen_hc_q4_residual_mix(const lie_qwen_hqv_binding *,
    const lie_qwen_hc_q4_residual *, void *stream);
bool lie_hip_qwen_hc_q4_residual_mix_packed_ffn(const lie_qwen_hqv_binding *,
    const lie_qwen_hc_q4_residual *, void *stream);
/* Select exactly one F32 publication: materialized normal, or scales
 * borrowed by the next ordinary layer. Both paths write norm_half.
 * With scales and next_weights, retire the incoming inject partials before
 * replacing them in place with the ordered partials of the next layer. */
bool lie_hip_qwen_hc_q4_residual_resume(float *res, const float *prior_out,
    const lie_qwen_hc_q4_residual *, const float *experts, const float *expert_weights,
    const float *shared, const float *gate, float *inject, const float *gamma,
    float *normal, float *norm_scales, void *norm_half, float eps,
    const float *next_weights, void *stream);
/* Retire the final row of the exact PP2048 Q4 residual before the head. */
bool lie_hip_qwen_hc_q4_retire_last(float *res, const float *prior_out,
    const lie_qwen_hc_q4_residual *, const float *experts, const float *expert_weights,
    const float *shared, const float *gate, const float *inject, void *stream);
/* Pass both weights and inject, or omit both after a verified fused handoff. */
bool lie_hip_qwen_hc_q4_norm_mix(const void *up, const void *low,
    const lie_qwen_hc_norm_state *norm, const float *weights, float *mixed,
    void *mixed_half, float *inject, void *stream);

#ifdef __cplusplus
}
#endif
#endif
