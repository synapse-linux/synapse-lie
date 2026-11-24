/* SPDX-License-Identifier: MIT */
/* RoPE frequency computation from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE. */
#include "lie/deepseek41_activation.h"
#include "deepseek41_device_internal.h"
#include <math.h>
#include <string.h>
#include <threads.h>

bool lie_deepseek41_activation_plan_make(const lie_deepseek41_activation_request *r,
    lie_deepseek41_activation_plan *out) {
    const uint32_t threads = 256u;
    if (!r || !out || !r->width || !r->rows)
        return false;
    uint32_t block;
    switch (r->format) {
    case LIE_DEEPSEEK41_BF16: block = 1u; break;
    case LIE_DEEPSEEK41_FP8_E8M0:
    case LIE_DEEPSEEK41_FP4_E8M0: block = 32u; break;
    case LIE_DEEPSEEK41_FP4_E4M3: block = 16u; break;
    default: return false;
    }
    const uint64_t count = (uint64_t)r->width * r->rows;
    if (r->width % block || count > SIZE_MAX / sizeof(float) ||
        (count + threads - 1u) / threads > INT32_MAX)
        return false;
    const uint32_t per_group = block == 1u ? threads : block * (threads / 32u);
    const uint64_t groups = (count + per_group - 1u) / per_group;
    if (groups > INT32_MAX)
        return false;
    *out = (lie_deepseek41_activation_plan){
        .bytes = (size_t)count * sizeof(float), .block = block,
        .grid = {(uint32_t)groups, 1u, 1u, threads}
    };
    return true;
}

static once_flag frequencies_once = ONCE_FLAG_INIT;
static float frequencies[2][LIE_DEEPSEEK41_ROTARY_WIDTH / 2u];

static void init_frequencies(void) {
    const double turn = 2.0 * 3.14159265358979323846;
    for (uint32_t kind = 0; kind < 2u; ++kind) {
        const float base = kind ? 160000.0f : 10000.0f;
        const float low = (float)floor(64.0 * log(65536.0 / (32.0 * turn)) / (2.0 * log(base)));
        const float high = (float)ceil(64.0 * log(65536.0 / turn) / (2.0 * log(base)));
        for (uint32_t i = 0; i < 32u; ++i) {
            float f = 1.0f / powf(base, (float)i / 32.0f);
            if (kind) {
                const float ramp = fminf(1.0f, fmaxf(0.0f, ((float)i - low) / (high - low)));
                const float smooth = 1.0f - ramp;
                f = (f / 16.0f) * (1.0f - smooth) + f * smooth;
            }
            frequencies[kind][i] = f;
        }
    }
}

bool lie_deepseek41_rope_plan_make(const lie_deepseek41_rope_request *r,
    lie_deepseek41_rope_plan *out) {
    if (!r || !out || r->width < LIE_DEEPSEEK41_ROTARY_WIDTH || !r->heads ||
        r->heads > LIE_DEEPSEEK41_HEADS || !r->rows ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT || !r->stride ||
        (uint64_t)r->start + (uint64_t)(r->rows - 1u) * r->stride >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT)
        return false;
    const uint64_t heads = (uint64_t)r->heads * r->rows;
    const uint64_t count = heads * r->width;
    if (count > SIZE_MAX / sizeof(float) ||
        (r->round_before_rotation && (count + 255u) / 256u > INT32_MAX))
        return false;
    call_once(&frequencies_once, init_frequencies);
    lie_deepseek41_rope_plan plan = {
        .bytes = (size_t)count * sizeof(float),
        .grid = {(uint32_t)((heads + 7u) / 8u), 1u, 1u, 256u},
        .round = {r->round_before_rotation ? (uint32_t)((count + 255u) / 256u) : 0u,
                  1u, 1u, 256u}
    };
    memcpy(plan.frequencies, frequencies[r->compressed], sizeof(plan.frequencies));
    *out = plan;
    return true;
}

bool lie_deepseek41_activation_span_valid(lie_deepseek41_device_span span, size_t bytes) {
    const size_t alignment = _Alignof(float);
    return lie_deepseek41_spans_valid(&span, &bytes, &alignment, 1u);
}
