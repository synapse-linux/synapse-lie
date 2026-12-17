/* SPDX-License-Identifier: MIT */
/* Bound G01.D dispatch audit. No performance samples from this relink. */
#include "lie/qwen_point_attention.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_uint accepted;

extern bool __real_lie_hip_qwen_point_f32(const lie_qwen_attention_plan *,
    const float *, const void *, const void *, float *, const uint32_t *, void *);

bool __wrap_lie_hip_qwen_point_f32(const lie_qwen_attention_plan *plan,
    const float *q, const void *k, const void *v, float *output,
    const uint32_t *position, void *stream) {
    if (!plan || plan->sparse || plan->heads_per_block != 3 ||
        plan->launch.x != 8 || plan->launch.y != 2048 || plan->launch.z != 1 ||
        plan->launch.threads != 256) abort();
    bool ok = __real_lie_hip_qwen_point_f32(plan,q,k,v,output,position,stream);
    if (ok) {
        unsigned n = atomic_fetch_add_explicit(&accepted, 1, memory_order_relaxed) + 1;
        if (n % 12 == 0) fprintf(stderr, "G01_POINT_HOST group=%u\n", n / 12);
    }
    return ok;
}

__attribute__((destructor)) static void report(void) {
    fprintf(stderr, "G01_POINT_HOST total=%u\n", atomic_load(&accepted));
}
