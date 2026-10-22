/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_Q8_NORM_VIEW_H
#define LIE_QUALIFY_HC_Q8_NORM_VIEW_H
#include "lie/qwen_hc.h"
#include "lie/qwen_stage.h"
/* Synthetic-only complete producer/down/mix contract. All buffers are borrowed
 * on one ordered stream. This header neither selects a model path nor elides
 * a live observable output. The original F16 down-input publication is kept. */
enum {
    LIE_HQV_RES, LIE_HQV_BLOCK, LIE_HQV_INJECT, LIE_HQV_GAMMA, LIE_HQV_NEXT_W,
    LIE_HQV_NORMAL, LIE_HQV_NORM_HALF, LIE_HQV_SCALES, LIE_HQV_NEXT,
    LIE_HQV_DOWN_W, LIE_HQV_UP_W, LIE_HQV_LOW, LIE_HQV_LOW_HALF,
    LIE_HQV_MIX, LIE_HQV_MIX_HALF, LIE_HQV_Q8, LIE_HQV_COUNT
};
typedef struct { void *data; size_t bytes; } lie_hqv_span;
typedef struct { uint32_t rows; lie_hqv_span span[LIE_HQV_COUNT]; } lie_hqv_binding;
static inline bool lie_hqv_valid(const lie_hqv_binding *b) {
    if (!b || b->rows < 96 || b->rows > 2049) return false;
    const size_t n = b->rows;
    lie_qwen_q8_stage_plan q;
    if (!lie_qwen_q8_stage_plan_make(n, 2560, &q)) return false;
    const size_t need[LIE_HQV_COUNT] = {
        n*10240*4, n*2560*4, n*12*4, 10240*4, 4*10240*4,
        n*10240*4, n*10240*2, n*4*4, n*12*4,
        320*10240*2, 10240*320*2, n*320*4, n*320*2,
        n*2560*4, n*2560*2, q.bytes
    };
    for (unsigned i = 0; i < LIE_HQV_COUNT; ++i) {
        uintptr_t p = (uintptr_t)b->span[i].data;
        if (!p || p%16 || b->span[i].bytes < need[i] || p > UINTPTR_MAX-need[i])
            return false;
        for (unsigned j = 0; j < i; ++j) {
            uintptr_t r = (uintptr_t)b->span[j].data;
            /* The existing producer consumes all injection inputs before its
             * barriers and final publication. Exact in-place next injection
             * is a qualified model contract; partial overlap is never valid. */
            if (i==LIE_HQV_NEXT && j==LIE_HQV_INJECT && p==r) continue;
            if (p < r+need[j] && r < p+need[i]) return false;
        }
    }
    return true;
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_q8_norm_view(const lie_hqv_binding *, bool candidate, void *stream);
/* Actual kernel identities for the synthetic graph binding gate only. */
void *lie_qualify_hc_q8_norm_view_function(bool candidate, unsigned stage);
#ifdef __cplusplus
}
#endif
#endif
