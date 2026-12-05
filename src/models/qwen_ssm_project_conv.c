/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_ssm_project_conv.h"
#include "lie/gguf.h"

#include <string.h>

uint32_t lie_qwen_ssm_project_conv_context_limit(const char *setting) {
    if (!setting || strcmp(setting, "1") == 0)
        return 16u * 1024u;
    return strcmp(setting, "deep") == 0 ? 256u * 1024u + 129u : 0u;
}

bool lie_qwen_ssm_project_conv_context_enabled(uint32_t limit, bool automatic,
        uint32_t position, uint32_t capacity) {
    if (position >= capacity)
        return false;
    if (capacity <= limit)
        return true;

    if (!automatic)
        return false;

    /* Original Q2/Q4 ABBA covers these TG128 windows at the measured capacities. */
    const uint32_t frontier128k = 128u * 1024u;
    if (capacity == frontier128k + 129u)
        return position >= frontier128k && position < frontier128k + 128u;
    const uint32_t first = 62u * 1024u, second = 64u * 1024u;
    return capacity == 66u * 1024u &&
        ((position >= first && position < first + 128u) ||
         (position >= second && position < second + 128u));
}

bool lie_qwen_ssm_project_conv_model_default(uint32_t position, uint32_t capacity,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type) {
    const bool antirez_q2 = gate_type == LIE_GGUF_IQ2_XXS && up_type == LIE_GGUF_IQ2_XXS &&
        down_type == LIE_GGUF_Q2_K;
    const bool antirez_q4 = gate_type == LIE_GGUF_Q4_K && up_type == LIE_GGUF_Q4_K &&
        down_type == LIE_GGUF_MXFP4;

    /* Original AR C1 ABBA covers both formats at 256K and Q2 at the short frontiers. */
    const uint32_t frontier256k = 256u * 1024u;
    if (capacity == frontier256k + 129u)
        return (antirez_q2 || antirez_q4) && position >= frontier256k && position < frontier256k + 128u;
    const uint32_t step = 2048u, last = 4u * step;
    return antirez_q2 && capacity == frontier256k && position >= step && position < last + 128u &&
        position % step < 128u;
}

bool lie_qwen_ssm_project_conv_select(const lie_qwen_dense_request *request, bool ordinary,
        bool matrix_rows, bool speculative, bool projections_ready, bool packed_ssm,
        uint32_t key_heads, uint32_t value_heads, uint32_t dimension, uint32_t taps) {
    return request && request->m == 16384 && !matrix_rows && !speculative &&
        !projections_ready && !packed_ssm && key_heads == 16 && value_heads == 48 &&
        dimension == 128 && taps == 4 && lie_qwen_vector_k_cooperative_eligible(request, ordinary);
}

bool lie_qwen_ssm_project_conv_bind(const lie_qwen_ssm_project_conv_binding *binding,
        const lie_qwen_dense_request *request, lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan plan;
    if (!binding || !out || !request || request->m != 16384 ||
        !lie_qwen_vector_k_cooperative_plan_make(request, &plan))
        return false;
    const lie_qwen_ssm_project_conv_input *projection = &binding->projection;
    if (projection->weight_bytes < 16384u * 80u * 34u || projection->input_bytes < 80u * 36u ||
        projection->output_bytes < 16384u * sizeof(float))
        return false;
    const void *spans[] = {projection->weights, projection->input, projection->output,
                           binding->taps, binding->history, binding->convolved};
    const size_t widths[] = {projection->weight_bytes, projection->input_bytes, projection->output_bytes,
                            4u * 10240u * sizeof(float), 3u * 10240u * sizeof(float),
                            10240u * sizeof(float)};
    const unsigned alignments[] = {2, 4, 4, 16, 4, 4};
    const size_t count = sizeof(spans) / sizeof(*spans);
    for (size_t i = 0; i < count; ++i) {
        const uintptr_t address = (uintptr_t)spans[i];
        if (!address || address % alignments[i] || address > UINTPTR_MAX - widths[i])
            return false;
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t previous = (uintptr_t)spans[j];
            if (address < previous + widths[j] && previous < address + widths[i])
                return false;
        }
    }
    *out = plan;
    return true;
}
