/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_Q4_RESIDUAL_H
#define LIE_QWEN_HC_Q4_RESIDUAL_H
#include "lie/qwen_hc_q8_norm_view.h"
#include "lie/qwen_hc_state.h"
#include "lie/qwen_hc_moe_next.h"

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
    /* Q2 borrows the same producer but retires the original F16 expert rows. */
    const lie_qwen_hc_moe_next_binding *half_resume;
} lie_qwen_hc_q4_residual;

enum { LIE_QWEN_Q4_TERMINAL_ROWS = LIE_QWEN_Q8_MACRO_TOKENS };

static inline bool lie_qwen_hc_q4_residual_spans_valid(
        const lie_qwen_hqv_binding *view, const lie_qwen_hc_q4_residual *state) {
    if (!view || !state || !state->panel ||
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

static inline bool lie_qwen_hc_q4_residual_view_valid(
        const lie_qwen_hqv_binding *view, const lie_qwen_hc_q4_residual *state) {
    return view && view->rows == 2048 &&
        lie_qwen_hc_q4_residual_spans_valid(view, state);
}

static inline bool lie_qwen_hc_q4_terminal_view_valid(
        const lie_qwen_hqv_binding *view, const lie_qwen_hc_q4_residual *state) {
    return view && view->rows == LIE_QWEN_Q4_TERMINAL_ROWS &&
        state && state->panel32_input && state->packed_mix_only &&
        lie_qwen_hc_q4_residual_spans_valid(view, state);
}

typedef struct {
    lie_qwen_hqv_binding view;
    lie_qwen_hc_q4_residual residual;
    lie_qwen_hc_down_chain_bindings down;
} lie_qwen_hc_q4_terminal_binding;

/* Derive a one-use suffix from a complete full-row binding. The caller
 * retains the original binding for final retirement and owns stream order. */
static inline bool lie_qwen_hc_q4_terminal_bind(const lie_qwen_hqv_binding *full,
        const lie_qwen_hc_q4_residual *state, lie_qwen_hc_q4_terminal_binding *out) {
    if (!out || !lie_qwen_hc_q4_residual_view_valid(full, state) ||
        state->pending || state->half_resume ||
        !state->panel32_input || !state->packed_mix_only)
        return false;
    const size_t first = full->rows - LIE_QWEN_Q4_TERMINAL_ROWS;
    const size_t row_bytes[LIE_QWEN_HQV_COUNT] = {
        10240u * 4u, 2560u * 4u, 12u * 4u, 0, 0, 10240u * 4u, 10240u * 2u,
        4u * 4u, 12u * 4u, 0, 0, 320u * 4u, 320u * 2u, 2560u * 4u, 2560u * 2u, 0
    };
    lie_qwen_q8_stage_plan prefix;
    if (!lie_qwen_q8_stage_plan_make(first, 2560, &prefix)) return false;
    lie_qwen_hc_q4_terminal_binding bound;
    bound.view = *full;
    bound.view.rows = LIE_QWEN_Q4_TERMINAL_ROWS;
    for (unsigned role = 0; role < LIE_QWEN_HQV_COUNT; ++role) {
        const size_t skip = role == LIE_QWEN_HQV_Q8 ? prefix.bytes : first * row_bytes[role];
        lie_qwen_hqv_span *span = &bound.view.span[role];
        if (span->bytes <= skip) return false;
        span->data = (void *)((uintptr_t)span->data + skip);
        span->bytes -= skip;
    }
    bound.residual = *state;
    bound.residual.weights.data = (void *)((uintptr_t)state->weights.data + first * 4 * sizeof(float));
    bound.residual.weights.bytes -= first * 4 * sizeof(float);
    const lie_qwen_hqv_span w = bound.view.span[LIE_QWEN_HQV_DOWN_W],
        x = bound.view.span[LIE_QWEN_HQV_NORM_HALF], d = bound.view.span[LIE_QWEN_HQV_LOW],
        h = bound.view.span[LIE_QWEN_HQV_LOW_HALF];
    const lie_qwen_hc_down_chain_bindings down = {
        w.data, x.data, (float *)d.data, h.data, w.bytes, x.bytes, d.bytes, h.bytes,
        LIE_QWEN_Q4_TERMINAL_ROWS, 320, 10240, 4
    };
    bound.down = down;
    lie_qwen_hc_down_chain_plan plan;
    if (!lie_qwen_hc_q4_terminal_view_valid(&bound.view, &bound.residual) ||
        !lie_qwen_hc_down_chain_plan_make(&bound.down, &plan)) return false;
    *out = bound;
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
bool lie_hip_qwen_hc_q4_terminal_down(const lie_qwen_hc_down_chain_bindings *, void *stream);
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
