/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ngram.h"
#include <limits.h>
#include <string.h>
void lie_qwen_ngram_options_init(lie_qwen_ngram_options *o) {
    if (o)
        *o =
            (lie_qwen_ngram_options){.abi_version = LIE_QWEN_NGRAM_ABI, .struct_bytes = sizeof(*o)};
}
bool lie_qwen_ngram_plan(const lie_qwen_ngram_options *o, const int32_t *history,
                         size_t history_count, const int32_t *tokens, size_t count, uint32_t *rows,
                         size_t capacity, int32_t *tail, size_t tail_capacity) {
    if (!o || o->abi_version != LIE_QWEN_NGRAM_ABI || o->struct_bytes != sizeof(*o) ||
        o->order < 2 || o->order > LIE_QWEN_NGRAM_ORDER || !o->heads_per_order ||
        o->heads_per_order > LIE_QWEN_NGRAM_HEADS / (o->order - 1) || o->eos_token > INT32_MAX ||
        !history || history_count < o->order - 1 || history_count >= LIE_QWEN_NGRAM_ORDER ||
        !tail || tail_capacity < history_count)
        return false;
    size_t heads = (o->order - 1) * o->heads_per_order;
    if (count > SIZE_MAX / heads || capacity < count * heads || (count && (!tokens || !rows)))
        return false;
    for (size_t h = 0; h < heads; ++h)
        if (!o->vocab[h] || o->offsets[h] > UINT32_MAX - (o->vocab[h] - 1))
            return false;
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] < 0)
            return false;
    int32_t previous[LIE_QWEN_NGRAM_ORDER - 1];
    memcpy(previous, history, history_count * sizeof(*history));
    for (size_t i = 0; i < count; ++i) {
        uint64_t ctx[LIE_QWEN_NGRAM_ORDER];
        ctx[0] = (uint64_t)tokens[i];
        bool cut = false;
        for (size_t j = 1; j < o->order; ++j) {
            int32_t token = previous[j - 1];
            cut |= token < 0 || (uint32_t)token == o->eos_token;
            ctx[j] = cut ? o->eos_token : (uint64_t)token;
        }
        for (size_t order = 2; order <= o->order; ++order) {
            uint64_t mixed = ctx[0] * o->multipliers[0];
            for (size_t j = 1; j < order; ++j)
                mixed ^= ctx[j] * o->multipliers[j];
            size_t base = (order - 2) * o->heads_per_order;
            for (size_t g = 0; g < o->heads_per_order; ++g) {
                size_t h = base + g;
                rows[i * heads + h] = (uint32_t)(mixed % o->vocab[h]) + o->offsets[h];
            }
        }
        for (size_t j = history_count; j-- > 1;)
            previous[j] = previous[j - 1];
        previous[0] = tokens[i];
    }
    memcpy(tail, previous, history_count * sizeof(*tail));
    return true;
}
