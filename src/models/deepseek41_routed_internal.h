/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ROUTED_INTERNAL_H
#define LIE_DEEPSEEK41_ROUTED_INTERNAL_H
#include <stdint.h>

#define LIE_DEEPSEEK41_ROUTED_QK 256u
#define LIE_DEEPSEEK41_ROUTED_Q8_BYTES 292u
#define LIE_DEEPSEEK41_ROUTED_IQ2_BYTES 66u
#define LIE_DEEPSEEK41_ROUTED_Q2_BYTES 84u
#define LIE_DEEPSEEK41_ROUTED_THREADS 256u
#define LIE_DEEPSEEK41_ROUTED_GATE_ROWS 128u
#define LIE_DEEPSEEK41_ROUTED_DOWN_ROWS (LIE_DEEPSEEK41_ROUTED_THREADS / 32u)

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
