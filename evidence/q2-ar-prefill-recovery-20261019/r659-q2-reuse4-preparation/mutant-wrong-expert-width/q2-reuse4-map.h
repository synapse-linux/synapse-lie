/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_REUSE4_MAP_H
#define LIE_QUALIFY_Q2_REUSE4_MAP_H
#include "q2-grid4-map.h"
#if defined(__HIPCC__) || defined(__HIP__)
#define LIE_Q2_REUSE4_HD __attribute__((host,device,always_inline)) inline
#else
#define LIE_Q2_REUSE4_HD inline
#endif

/* All CTAs in one physical four-descriptor group inspect the same immutable
 * expert IDs. The high 16 bits are a token-tile offset, not an expert ID.
 * No padded descriptor may be read, including in the final partial group. */
static LIE_Q2_REUSE4_HD bool
lie_q2_reuse4_group(const int32_t *tiles, uint32_t group, uint32_t live) {
    if (live < 2)
        return false;
    const uint32_t a = (uint32_t)tiles[group] & UINT32_C(4294967295);
    const uint32_t b = (uint32_t)tiles[group + 1] & UINT32_C(4294967295);
    if (a == b)
        return true;
    if (live < 3)
        return false;
    const uint32_t c = (uint32_t)tiles[group + 2] & UINT32_C(4294967295);
    if (a == c || b == c)
        return true;
    if (live < 4)
        return false;
    const uint32_t d = (uint32_t)tiles[group + 3] & UINT32_C(4294967295);
    return a == d || b == d || c == d;
}

/* The decision belongs to a complete physical group, never to its individual
 * mapped coordinates. Both choices are bijections within that same group. */
static LIE_Q2_REUSE4_HD lie_q2_grid4_coordinate
lie_q2_reuse4_unchecked(uint32_t x, uint32_t y, uint32_t descriptors,
                        const int32_t *tiles) {
    const uint32_t group = y & ~UINT32_C(3);
    const uint32_t remaining = descriptors - group;
    const uint32_t live = remaining < 4 ? remaining : 4;
    if (lie_q2_reuse4_group(tiles, group, live))
        return lie_q2_grid4_unchecked(x, y, descriptors);
    const lie_q2_grid4_coordinate native = {x, y};
    return native;
}

static LIE_Q2_REUSE4_HD bool
lie_q2_reuse4_checked(uint32_t x, uint32_t y, uint32_t descriptors,
                      const int32_t *tiles, lie_q2_grid4_coordinate *out) {
    if (!out || !tiles || x >= 20 || !descriptors || y >= descriptors)
        return false;
    *out = lie_q2_reuse4_unchecked(x, y, descriptors, tiles);
    return true;
}
#undef LIE_Q2_REUSE4_HD
#endif
