/* SPDX-License-Identifier: MIT */
/* G01 qualification only. Link both wrappers into one private C1 benchmark.
 * The existing model selector validates the dense shape before either call. */
#include "lie/hip_qwen_attention.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PARAMETERS const lie_qwen_attention_plan *plan, const float *query, \
    const void *keys, const void *values, const uint32_t *mask, uint32_t words, \
    float *output, const uint32_t *position, void *stream
#define ARGUMENTS plan, query, keys, values, mask, words, output, position, stream

extern bool __real_lie_hip_qwen_attention_head_quad_scatter_ar(PARAMETERS);
extern bool __real_lie_hip_qwen_attention_head_quad_scatter_prefetch(PARAMETERS);

/* One C1 owner. Count successful host submissions, never device completion. */
static _Thread_local unsigned regular, redirected, native;

static bool record(bool submitted, unsigned *calls) {
    if (submitted) {
        ++*calls;
        if (regular + redirected + native >= 12)
            fprintf(stderr, "G01_SCATTER %u %u %u\n", regular, redirected, native);
    }
    return submitted;
}

bool __wrap_lie_hip_qwen_attention_head_quad_scatter_ar(PARAMETERS) {
    const char *arm = getenv("G01_AR_LOOKAHEAD");
    if (arm && !strcmp(arm, "1"))
        return record(__real_lie_hip_qwen_attention_head_quad_scatter_prefetch(ARGUMENTS),
                      &redirected);
    if (!arm || strcmp(arm, "0"))
        return false;
    return record(__real_lie_hip_qwen_attention_head_quad_scatter_ar(ARGUMENTS), &regular);
}

bool __wrap_lie_hip_qwen_attention_head_quad_scatter_prefetch(PARAMETERS) {
    return record(__real_lie_hip_qwen_attention_head_quad_scatter_prefetch(ARGUMENTS), &native);
}
