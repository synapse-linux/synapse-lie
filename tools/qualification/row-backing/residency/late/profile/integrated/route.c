/* SPDX-License-Identifier: MIT */
/* Link only into the private diagnostic. The timed client is unmodified. */
#include "lie/executor.h"
#include "lie/hip_qwen_f16_projection.h"
#include "lie/hip_qwen_routed.h"
#include "lie/qwen_hc_q4_residual.h"
#include "lie/qwen_moe_vector.h"
#include <stdio.h>

struct calls {
    unsigned decisions, start, count, capacity, extended, allowed;
    unsigned panel, resume, wide, padded, packed, retire;
};
static _Thread_local struct calls *prompt;

extern bool __real_lie_qwen_q4_prefill_chunk_selected(uint32_t, uint32_t, uint32_t, bool);
bool __wrap_lie_qwen_q4_prefill_chunk_selected(uint32_t start, uint32_t count,
                                                uint32_t capacity, bool extended) {
    bool allowed = __real_lie_qwen_q4_prefill_chunk_selected(start, count, capacity, extended);
    if (prompt) {
        ++prompt->decisions;
        prompt->start = start;
        prompt->count = count;
        prompt->capacity = capacity;
        prompt->extended = extended;
        prompt->allowed = allowed;
    } else {
        fputs("G01_OUTSIDE_PREFILL\n", stderr);
    }
    return allowed;
}

extern bool __real_lie_hip_qwen_ssm_project_panel16(const void *, const void *, float *, void *);
bool __wrap_lie_hip_qwen_ssm_project_panel16(const void *weights, const void *panel, float *out,
                                              void *stream) {
    bool ok = __real_lie_hip_qwen_ssm_project_panel16(weights, panel, out, stream);
    if (ok && prompt) ++prompt->panel;
    return ok;
}

extern bool __real_lie_hip_qwen_hc_q4_residual_resume(float *, const float *,
    const lie_qwen_hc_q4_residual *, const float *, const float *, const float *,
    const float *, float *, const float *, float *, float *, void *, float, const float *, void *);
bool __wrap_lie_hip_qwen_hc_q4_residual_resume(float *res, const float *prior,
    const lie_qwen_hc_q4_residual *state, const float *experts, const float *weights,
    const float *shared, const float *gate, float *inject, const float *gamma,
    float *normal, float *scales, void *half, float eps, const float *next, void *stream) {
    bool ok = __real_lie_hip_qwen_hc_q4_residual_resume(res, prior, state, experts, weights,
        shared, gate, inject, gamma, normal, scales, half, eps, next, stream);
    if (ok && prompt) ++prompt->resume;
    return ok;
}

#define COUNT_DOWN(name, field) \
    extern bool __real_##name(const lie_qwen_routed_request *, const lie_qwen_routed_bindings *, void *); \
    bool __wrap_##name(const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b, void *s) { \
        bool ok = __real_##name(r, b, s); \
        if (ok && prompt && r && r->operation == LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN) ++prompt->field; \
        return ok; \
    }
COUNT_DOWN(lie_hip_qwen_routed, wide)
COUNT_DOWN(lie_hip_qwen_q4_down_padding_row, padded)
COUNT_DOWN(lie_hip_qwen_q4_down_retire16, retire)

extern bool __real_lie_hip_qwen_q4_down_plane128(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, size_t, uint32_t, bool, void *);
bool __wrap_lie_hip_qwen_q4_down_plane128(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, size_t bytes, uint32_t rows, bool alias, void *stream) {
    bool ok = __real_lie_hip_qwen_q4_down_plane128(r, b, bytes, rows, alias, stream);
    if (ok && prompt) ++prompt->packed;
    return ok;
}

extern lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *ids, size_t n, lie_error *e) {
    if (prompt) return LIE_INVALID;
    struct calls t = {0};
    prompt = &t;
    lie_status status = __real_lie_sequence_prefill(s, ids, n, e);
    prompt = NULL;
    if (status == LIE_OK)
        fprintf(stderr, "G01_PREFILL [%zu,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]\n", n,
                t.decisions, t.start, t.count, t.capacity, t.extended, t.allowed, t.panel,
                t.resume, t.wide, t.padded, t.packed, t.retire);
    return status;
}

/* Catch binding drift even though the linker resolves the wrapped names. */
#define SAME_PROTO(name) _Static_assert(_Generic(&__wrap_##name, \
    __typeof__(&name): 1, default: 0), "incompatible signature " #name)
SAME_PROTO(lie_sequence_prefill);
SAME_PROTO(lie_qwen_q4_prefill_chunk_selected);
SAME_PROTO(lie_hip_qwen_ssm_project_panel16);
SAME_PROTO(lie_hip_qwen_hc_q4_residual_resume);
SAME_PROTO(lie_hip_qwen_routed);
SAME_PROTO(lie_hip_qwen_q4_down_padding_row);
SAME_PROTO(lie_hip_qwen_q4_down_retire16);
SAME_PROTO(lie_hip_qwen_q4_down_plane128);
