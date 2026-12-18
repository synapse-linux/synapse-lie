/* SPDX-License-Identifier: MIT */
/* Private linker probe for the C1 PP2048 Q2 comparison. Never linked into
 * the installed clients. The capture arm is excluded from all rate samples. */
#include "artifact_sha256.h"
#include "lie/hip_qwen_hc.h"
#include "lie/qwen_hc_q4_residual.h"
#include "lie/state.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned regular, produced, resumed; } submissions;
static _Thread_local submissions *active;

extern bool __real_lie_hip_qwen_hc_q4_residual_produce(
    const lie_qwen_hqv_binding *, const lie_qwen_hc_q4_residual *, float, void *);
bool __wrap_lie_hip_qwen_hc_q4_residual_produce(
    const lie_qwen_hqv_binding *binding, const lie_qwen_hc_q4_residual *residual,
    float eps, void *stream) {
    bool ok = __real_lie_hip_qwen_hc_q4_residual_produce(binding, residual, eps, stream);
    if (ok && active && residual && residual->half_resume) ++active->produced;
    return ok;
}

extern bool __real_lie_hip_qwen_hc_moe_register_even(
    const lie_qwen_hc_moe_next_binding *, float, void *);
bool __wrap_lie_hip_qwen_hc_moe_register_even(
    const lie_qwen_hc_moe_next_binding *binding, float eps, void *stream) {
    bool ok = __real_lie_hip_qwen_hc_moe_register_even(binding, eps, stream);
    if (ok && active) ++active->regular;
    return ok;
}

extern bool __real_lie_hip_qwen_hc_moe_half_resume(
    const lie_qwen_hc_moe_next_binding *, lie_qwen_hc_moe_next_buffer,
    lie_qwen_hc_moe_next_buffer, float, void *);
bool __wrap_lie_hip_qwen_hc_moe_half_resume(
    const lie_qwen_hc_moe_next_binding *binding, lie_qwen_hc_moe_next_buffer row,
    lie_qwen_hc_moe_next_buffer weights, float eps, void *stream) {
    bool ok = __real_lie_hip_qwen_hc_moe_half_resume(binding, row, weights, eps, stream);
    if (ok && active) ++active->resumed;
    return ok;
}

static void digest(const void *p, size_t bytes, char out[65]) {
    lie_artifact_sha256 h;
    lie_artifact_sha256_init(&h);
    lie_artifact_sha256_update(&h, p, bytes);
    lie_artifact_sha256_finish(&h, out);
}

static bool capture(lie_sequence *s, submissions calls, lie_error *error) {
    lie_state_layout layout = {0};
    uint64_t bytes = 0, budget = 0;
    size_t count = 0, actual = 0;
    if (lie_sequence_logits(s, NULL, 0, &count, error) != LIE_BUFFER_SMALL ||
        !count || count > 1048576 ||
        lie_state_plan(s, &layout, &budget, error) != LIE_OK ||
        layout.token_count != 2048 || layout.context_tokens != 4096 ||
        !lie_state_validate(&layout, &bytes) || !bytes || bytes > (UINT64_C(2) << 30))
        return false;
    float *scores = malloc(count * sizeof(*scores));
    unsigned char *data = calloc(1, (size_t)bytes);
    bool ok = scores && data &&
        lie_sequence_logits(s, scores, count, &actual, error) == LIE_OK && actual == count &&
        lie_sequence_state_read(s, &layout, data, (size_t)bytes, error) == LIE_OK;
    for (size_t i = 0; ok && i < count; ++i) ok = isfinite(scores[i]);
    if (ok) {
        char logits[65], state[65];
        digest(scores, count * sizeof(*scores), logits);
        /* Hash typed sections separately. Live domain IDs and inter-section
         * padding do not identify the model payload across process starts. */
        for (uint32_t i = 0; i < layout.section_count; ++i) {
            const lie_state_section *part = &layout.sections[i];
            digest(data + part->offset, (size_t)part->bytes, state);
            fprintf(stderr, "G01_PART %u %u %u %u %u", i, part->role, part->layer,
                    part->dtype, part->rank);
            for (uint32_t j = 0; j < part->rank; ++j)
                fprintf(stderr, " %" PRIu64, part->shape[j]);
            fprintf(stderr, " %" PRIu64 " %s\n", part->bytes, state);
        }
        fprintf(stderr, "G01_HC %u %u %u %u %zu %s\n", calls.regular, calls.produced,
                calls.resumed, layout.section_count, actual, logits);
    }
    free(data);
    free(scores);
    return ok;
}

extern lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *,
                                              size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *ids,
                                       size_t tokens, lie_error *error) {
    if (!getenv("G01_CAPTURE_HC"))
        return __real_lie_sequence_prefill(s, ids, tokens, error);
    if (active || tokens != 2048) return LIE_INVALID;
    submissions calls = {0};
    active = &calls;
    lie_status status = __real_lie_sequence_prefill(s, ids, tokens, error);
    active = NULL;
    if (status != LIE_OK) return status;
    lie_error probe = {0};
    if (!capture(s, calls, &probe)) {
        fprintf(stderr, "G01_HC capture failed %s\n", probe.message);
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
