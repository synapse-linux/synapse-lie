/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_GRID4_MAP_H
#define LIE_QUALIFY_Q2_GRID4_MAP_H
#include <stdbool.h>
#include <stdint.h>
#if defined(__HIPCC__) || defined(__HIP__)
#define LIE_Q2_GRID4_HD __attribute__((host,device,always_inline)) inline
#else
#define LIE_Q2_GRID4_HD inline
#endif
typedef struct {
    uint32_t feature, descriptor;
} lie_q2_grid4_coordinate;

/* Private exact-M2560/BM128 grid: x < 20, y < descriptors. No descriptor
 * payload is inspected or reordered. Each final partial group is transposed
 * with its actual width, so no padded coordinate or empty CTA is introduced. */
static LIE_Q2_GRID4_HD lie_q2_grid4_coordinate
lie_q2_grid4_unchecked(uint32_t x, uint32_t y, uint32_t descriptors) {
    const uint32_t group = y & ~UINT32_C(3);
    const uint32_t within = x + UINT32_C(20) * (y & UINT32_C(3));
    const uint32_t remaining = descriptors - group;
    lie_q2_grid4_coordinate result;
    if (remaining >= 4) {
        result.feature = within >> 2;
        result.descriptor = group + (within & 3);
    } else if (remaining == 3) {
        result.feature = within / 3;
        result.descriptor = group + within % 3;
    } else if (remaining == 2) {
        result.feature = within >> 1;
        result.descriptor = group + (within & 1);
    } else {
        result.feature = within;
        result.descriptor = group;
    }
    return result;
}

/* Checked CPU/fixture boundary; refusal leaves the caller's output intact. */
static LIE_Q2_GRID4_HD bool
lie_q2_grid4_checked(uint32_t x, uint32_t y, uint32_t descriptors,
                     lie_q2_grid4_coordinate *out) {
    if (!out || x >= 20 || !descriptors || y >= descriptors)
        return false;
    *out = lie_q2_grid4_unchecked(x, y, descriptors);
    return true;
}
#undef LIE_Q2_GRID4_HD
#endif
