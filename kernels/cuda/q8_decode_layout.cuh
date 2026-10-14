// SPDX-License-Identifier: MIT
// Lossless code-plane address adaptation of Spark qmm_decode.cu::load.
#pragma once
#include <stdint.h>
namespace lie_q8_layout {
__device__ __forceinline__ uint64_t code_block(unsigned row,unsigned group,
        unsigned groups,unsigned padded_n) {
#ifdef LIE_Q8_SOURCE_TILE_CANDIDATE
    (void)padded_n;
    return ((uint64_t)(row/64u)*groups+group)*64u+row%64u;
#else
    (void)groups;
    return (uint64_t)group*padded_n+row;
#endif
}
}
