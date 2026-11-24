/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ATTENTION_BOUNDS_H
#define LIE_DEEPSEEK41_ATTENTION_BOUNDS_H
#include "lie/deepseek41_attention.h"

#if defined(__HIP__) || defined(__CUDACC__)
#define LIE_DEEPSEEK41_TARGET __host__ __device__
#else
#define LIE_DEEPSEEK41_TARGET
#endif

/* The request and token index have already passed the attention plan. */
LIE_DEEPSEEK41_TARGET static inline lie_deepseek41_attention_bounds
lie_deepseek41_attention_bounds_at(lie_deepseek41_attention_request r, uint32_t token) {
    const uint32_t end = r.start + token + 1u;
    const uint32_t raw_begin = r.start + r.rows - r.raw_rows;
    const uint32_t window_begin = end > LIE_DEEPSEEK41_RAW_WINDOW ? end - LIE_DEEPSEEK41_RAW_WINDOW : 0u;
    const uint32_t begin = raw_begin > window_begin ? raw_begin : window_begin;
    const uint32_t count = end - begin;
    const uint32_t first = (r.raw_ring_start + begin - raw_begin) % r.raw_capacity;
    const uint32_t visible = r.ratio ? end / r.ratio : 0u;
    const lie_deepseek41_attention_bounds bounds = {first, count, visible};
    return bounds;
}

#undef LIE_DEEPSEEK41_TARGET
#endif
