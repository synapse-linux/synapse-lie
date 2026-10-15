/* SPDX-License-Identifier: MIT */
/* CPU-only physical-index planning; no model weights or numerical forward. */
#include "lie/qwen_ngram.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

enum { TOKENS = 8192, HISTORY = LIE_QWEN4EXP_NGRAM_ORDER - 1,
       HEADS = HISTORY * 4 };

static void segmented(const lie_qwen_ngram_options *o, const int32_t *tokens,
                      const uint32_t *whole, const int32_t *whole_tail,
                      size_t chunk) {
    uint32_t *rows = malloc(TOKENS * HEADS * sizeof(*rows));
    assert(rows);
    int32_t history[HISTORY], tail[HISTORY];
    for (size_t i = 0; i < HISTORY; ++i) history[i] = -1;
    for (size_t begin = 0; begin < TOKENS; begin += chunk) {
        size_t count = TOKENS - begin < chunk ? TOKENS - begin : chunk;
        assert(lie_qwen_ngram_plan(o, history, HISTORY, tokens + begin, count,
                                   rows + begin * HEADS, count * HEADS,
                                   tail, HISTORY));
        memcpy(history, tail, sizeof(history));
    }
    assert(!memcmp(rows, whole, TOKENS * HEADS * sizeof(*rows)));
    assert(!memcmp(history, whole_tail, sizeof(history)));
    free(rows);
}

int main(void) {
    lie_qwen_ngram_options o;
    lie_qwen_ngram_options_init(&o);
    o.order = LIE_QWEN4EXP_NGRAM_ORDER;
    o.heads_per_order = 4;
    o.eos_token = 42;
    for (size_t i = 0; i < o.order; ++i)
        o.multipliers[i] = UINT64_C(0x9e3779b97f4a7c15) ^
                           (UINT64_C(0x100000001b3) * (i + 1));
    for (size_t i = 0; i < HEADS; ++i) {
        o.vocab[i] = 30001 + (uint32_t)i;
        o.offsets[i] = (uint32_t)(i * 30032);
    }
    int32_t *tokens = malloc(TOKENS * sizeof(*tokens));
    uint32_t *whole = malloc(TOKENS * HEADS * sizeof(*whole));
    assert(tokens && whole);
    for (size_t i = 0; i < TOKENS; ++i)
        tokens[i] = (int32_t)((i * 7919 + (i >> 5) * 13) % 200000);
    tokens[2047] = tokens[4095] = tokens[4096] = o.eos_token;
    int32_t history[HISTORY], tail[HISTORY];
    for (size_t i = 0; i < HISTORY; ++i) history[i] = -1;
    assert(lie_qwen_ngram_plan(&o, history, HISTORY, tokens, TOKENS, whole,
                               TOKENS * HEADS, tail, HISTORY));
    segmented(&o, tokens, whole, tail, 2048);
    segmented(&o, tokens, whole, tail, 4096);
    free(whole);
    free(tokens);
    return 0;
}
