/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_SUBWAVE_PAIRS_MAP_H
#define LIE_QUALIFY_Q8_SUBWAVE_PAIRS_MAP_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_Q8_SUBWAVE_HD __host__ __device__
#else
#define LIE_Q8_SUBWAVE_HD
#endif
typedef struct {
    uint32_t row_in_pair, logical_lane, kb, kqs;
} lie_q8_subwave_owner;
/* thread<32, part<2, step<10. Each physical lane owns two adjacent native
 * logical lanes in one row. Each half-wave owns one complete output row. */
static LIE_Q8_SUBWAVE_HD inline lie_q8_subwave_owner
lie_q8_subwave_coordinate(uint32_t thread, uint32_t part, uint32_t step) {
    const uint32_t lane = 2u * (thread & 15u) + part;
    const lie_q8_subwave_owner c = {
        thread >> 4, lane, lane / 4u + step * 8u, 2u * (lane % 4u)
    };
    return c;
}
#undef LIE_Q8_SUBWAVE_HD
#endif
