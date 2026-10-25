/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_MAP_H
#define LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_MAP_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_Q8_PARALLEL_HD __host__ __device__
#else
#define LIE_Q8_PARALLEL_HD
#endif
typedef struct {
    uint32_t row, producer, lane, step, kb, kqs;
} lie_q8_parallel_owner;
/* Pure coordinate contract used by the actual private numerical entry.
 * Preconditions: thread<128, local<5. Each row retains the native two-wave
 * distribution and ten ordered K groups. No addresses or allocations. */
static LIE_Q8_PARALLEL_HD inline lie_q8_parallel_owner
lie_q8_parallel_coordinate(uint32_t thread, uint32_t local) {
    const uint32_t lane = thread % 32u, producer = (thread / 32u) % 2u;
    const uint32_t step = producer + 2u * local;
    const lie_q8_parallel_owner c = {thread / 64u, producer, lane, step,
                                    lane / 4u + step * 8u, 2u * (lane % 4u)};
    return c;
}
#undef LIE_Q8_PARALLEL_HD
#endif
