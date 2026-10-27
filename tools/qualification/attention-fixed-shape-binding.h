/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_FIXED_SHAPE_BINDING_H
#define LIE_QUALIFY_ATTENTION_FIXED_SHAPE_BINDING_H
#include "lie/hip_qwen_f16_projection.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Synthetic qualification only. Device pointers are borrowed identities:
 * validation never dereferences them or accesses a model/GPU. The range limit
 * bounds this fixture, not the production attention planner or model context. */
enum {
    LIE_AQ_WEIGHTS, LIE_AQ_INPUT, LIE_AQ_Q_GAMMA, LIE_AQ_K_GAMMA,
    LIE_AQ_QUERY, LIE_AQ_GATE, LIE_AQ_KEYS, LIE_AQ_VALUES, LIE_AQ_POSITION,
    LIE_AQ_ROPE, LIE_AQ_ROPE_POSITIONS, LIE_AQ_ROPE_FREQUENCIES,
    LIE_AQ_VIEWS
};
enum {
    LIE_AQ_M = 13312, LIE_AQ_K = 2560, LIE_AQ_HEAD_DIM = 256,
    LIE_AQ_QUERY_WIDTH = 6144, LIE_AQ_KV_WIDTH = 512,
    LIE_AQ_MAX_ROWS = 8192, LIE_AQ_MAX_POSITION = 262144,
    LIE_AQ_MAX_KV_ROWS = LIE_AQ_MAX_POSITION + LIE_AQ_MAX_ROWS
};
typedef struct { const void *data; size_t bytes; } lie_aq_view;
typedef struct {
    lie_aq_view views[LIE_AQ_VIEWS];
    uint32_t rows, position_value, kv_rows;
    float theta, eps;
    /* Exact host copy to upload; pointers inside it are device identities. */
    lie_qwen_device_rope rope_value;
} lie_aq_binding;

static inline bool lie_aq_view_valid(lie_aq_view view, size_t need,
                                     size_t alignment) {
    const uintptr_t p = (uintptr_t)view.data;
    return p && !(p % alignment) && view.bytes >= need &&
           view.bytes <= UINTPTR_MAX - p;
}

static inline bool lie_aq_valid(const lie_aq_binding *b) {
    lie_qwen_f16_projection_plan p;
    if (!b || sizeof(void *) != 8 || sizeof(size_t) != 8 ||
        sizeof(lie_qwen_attention_projection_output) != 72 ||
        b->rows > LIE_AQ_MAX_ROWS || b->position_value > LIE_AQ_MAX_POSITION ||
        b->kv_rows > LIE_AQ_MAX_KV_ROWS ||
        (uint64_t)b->position_value + b->rows > b->kv_rows ||
        !isfinite(b->theta) || b->theta <= 0 ||
        !isfinite(b->eps) || b->eps <= 0 ||
        !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_ATTENTION,
            b->rows, LIE_AQ_M, LIE_AQ_K, &p)) return false;
    const size_t need[LIE_AQ_VIEWS] = {
        (size_t)LIE_AQ_M * (LIE_AQ_K / 32) * 34,
        (size_t)b->rows * LIE_AQ_K * 2,
        LIE_AQ_HEAD_DIM * sizeof(float), LIE_AQ_HEAD_DIM * sizeof(float),
        (size_t)b->rows * LIE_AQ_QUERY_WIDTH * sizeof(float),
        (size_t)b->rows * LIE_AQ_QUERY_WIDTH * sizeof(float),
        (size_t)b->kv_rows * LIE_AQ_KV_WIDTH * 2,
        (size_t)b->kv_rows * LIE_AQ_KV_WIDTH * 2, sizeof(uint32_t),
        sizeof(lie_qwen_device_rope),
        (size_t)b->rope_value.prefix_length * 3 * sizeof(int32_t),
        32 * sizeof(float)
    };
    const size_t alignment[LIE_AQ_VIEWS] = {2,16,4,4,4,4,2,2,4,8,4,4};
    if (!b->views[LIE_AQ_ROPE].data) {
        if (b->views[LIE_AQ_ROPE].bytes || b->rope_value.positions ||
            b->rope_value.prefix_length || b->rope_value.delta ||
            b->rope_value.lie_frequencies || b->rope_value.lie_rotary_dim ||
            b->rope_value.lie_attention != 1.0f) return false;
    } else {
        if (b->rope_value.prefix_length > b->kv_rows ||
            b->rope_value.positions != b->views[LIE_AQ_ROPE_POSITIONS].data ||
            b->rope_value.lie_frequencies != b->views[LIE_AQ_ROPE_FREQUENCIES].data ||
            !isfinite(b->rope_value.lie_attention) ||
            b->rope_value.lie_attention <= 0 ||
            (b->rope_value.prefix_length && !b->rope_value.positions)) return false;
    }
    for (unsigned i=0; i<LIE_AQ_VIEWS; ++i) {
        const bool optional = i >= LIE_AQ_ROPE;
        if (optional && !b->views[i].data) {
            if (b->views[i].bytes) return false;
            continue;
        }
        if (i == LIE_AQ_ROPE_POSITIONS && !b->rope_value.prefix_length)
            return false;
        if (!lie_aq_view_valid(b->views[i], need[i], alignment[i])) return false;
        const uintptr_t start = (uintptr_t)b->views[i].data;
        for (unsigned j=0; j<i; ++j) if (b->views[j].data) {
            const uintptr_t prior = (uintptr_t)b->views[j].data;
            if (start < prior + b->views[j].bytes &&
                prior < start + b->views[i].bytes) return false;
        }
    }
    /* Optional arrays are meaningless without the uploaded structured view. */
    if (!b->views[LIE_AQ_ROPE].data &&
        (b->views[LIE_AQ_ROPE_POSITIONS].data ||
         b->views[LIE_AQ_ROPE_FREQUENCIES].data)) return false;
    return true;
}

static inline bool lie_aq_arg(const void *actual, const void *expected,
                               size_t bytes) {
    return actual && !memcmp(actual, expected, bytes);
}

/* Native and private R459 entries both have the same twelve-argument/160B
 * launch ABI. Module/symbol identity is checked by the separate GPU observer.
 * This checks actual HIP-owned host argument values, not a copied argv label. */
static inline bool lie_aq_graph_node(const lie_aq_binding *b,
    const void *const *args, size_t nargs, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
    if (!lie_aq_valid(b) || !args || nargs != 12 || !grid || !block ||
        dynamic_lds || grid[0] != (b->rows + 127u) / 128u ||
        grid[1] != 52 || grid[2] != 1 || block[0] != 256 ||
        block[1] != 1 || block[2] != 1) return false;
    const void *null_pointer = NULL;
    const size_t rows = b->rows, m = LIE_AQ_M, k = LIE_AQ_K;
    const lie_qwen_attention_projection_output output = {
        (const float *)b->views[LIE_AQ_Q_GAMMA].data,
        (const float *)b->views[LIE_AQ_K_GAMMA].data,
        (float *)b->views[LIE_AQ_QUERY].data,
        (float *)b->views[LIE_AQ_GATE].data,
        (void *)b->views[LIE_AQ_KEYS].data,
        (void *)b->views[LIE_AQ_VALUES].data,
        (const uint32_t *)b->views[LIE_AQ_POSITION].data,
        b->theta, b->eps,
        (const lie_qwen_device_rope *)b->views[LIE_AQ_ROPE].data
    };
    if (!lie_aq_arg(args[0], &b->views[LIE_AQ_WEIGHTS].data, sizeof(void *)) ||
        !lie_aq_arg(args[1], &b->views[LIE_AQ_INPUT].data, sizeof(void *)) ||
        !lie_aq_arg(args[3], &rows, sizeof(rows)) ||
        !lie_aq_arg(args[4], &m, sizeof(m)) ||
        !lie_aq_arg(args[5], &k, sizeof(k)) ||
        !lie_aq_arg(args[11], &output, sizeof(output))) return false;
    const unsigned unused[] = {2,6,7,8,9,10};
    for (unsigned i=0; i<sizeof(unused)/sizeof(unused[0]); ++i)
        if (!lie_aq_arg(args[unused[i]], &null_pointer, sizeof(null_pointer)))
            return false;
    return true;
}
#endif
