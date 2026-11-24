/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ROUTED_INTERNAL_H
#define LIE_DEEPSEEK41_ROUTED_INTERNAL_H
#include "lie/deepseek41_layout.h"
#include <stdbool.h>
#include <stdint.h>

#define LIE_DEEPSEEK41_ROUTED_QK 256u
#define LIE_DEEPSEEK41_ROUTED_Q8_BYTES 292u
#define LIE_DEEPSEEK41_ROUTED_IQ2_BYTES 66u
#define LIE_DEEPSEEK41_ROUTED_Q2_BYTES 84u
#define LIE_DEEPSEEK41_ROUTED_THREADS 256u
#define LIE_DEEPSEEK41_ROUTED_GATE_ROWS 128u
#define LIE_DEEPSEEK41_ROUTED_DOWN_ROWS (LIE_DEEPSEEK41_ROUTED_THREADS / 32u)

typedef struct {
    uint32_t first, end;
    bool resume, save;
} lie_deepseek41_routed_slice;

/* token is relative to the first row of the nonempty window. */
#if defined(__HIP__)
__host__ __device__
#endif
static inline lie_deepseek41_routed_slice lie_deepseek41_routed_row_slice(
    uint32_t token, uint32_t skip, uint32_t count) {
    const uint32_t base = token * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const uint32_t row_end = base + LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const uint32_t first = base < skip ? skip : base;
    const uint32_t end = row_end < skip + count ? row_end : skip + count;
    lie_deepseek41_routed_slice slice = {first - skip, end - skip, first != base, end != row_end};
    return slice;
}

#if defined(__HIP__)
__host__ __device__
#endif
static inline float lie_deepseek41_routed_q2_value(const uint8_t *scales, const uint8_t *quants,
    uint32_t index, float delta, float minimum) {
    const uint32_t scale = scales[index / 16u];
    const uint32_t shift = 2u * ((index / 32u) % 4u);
    const uint32_t code = (quants[(index / 128u) * 32u + index % 32u] >> shift) & 3u;
    return delta * (float)(scale & 15u) * (float)code - minimum * (float)(scale >> 4u);
}

#endif
