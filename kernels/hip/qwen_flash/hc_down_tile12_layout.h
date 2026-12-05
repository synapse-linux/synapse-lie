/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdint.h>

enum {
    HC_TILE_LANES = 32,
    HC_TILE_WORDS = 128,
    HC_TILE_PACKED_BYTES = 192,
    HC_TILE_RAW_BYTES = 256,
    HC_TILE_CONSTANT_BITS = 0x4007,
    HC_TILE_COMPACT_FLAG = 16,
    HC_TILE_OFFSET_MASK = 63,
};

#if defined(__HIP__)
#define HC_TILE_INLINE static __device__ __forceinline__
#else
#define HC_TILE_INLINE static inline
#endif

HC_TILE_INLINE uint32_t hc_tile_decode_pair(uint32_t codes, uint32_t fixed) {
    const uint32_t spaced = (codes & 0xfffu) | ((codes & 0xfff000u) << 4);
    return fixed | ((spaced & 0x07ff07ffu) << 3) | ((spaced & 0x08000800u) << 4);
}

HC_TILE_INLINE void hc_tile_decode_lane(uint32_t lo, uint16_t hi, uint32_t descriptor,
                                       uint32_t pairs[2]) {
    const uint32_t constant = (descriptor & 7u) | ((descriptor & 8u) << 11);
    const uint32_t fixed = constant | (constant << 16);
    pairs[0] = hc_tile_decode_pair(lo, fixed);
    pairs[1] = hc_tile_decode_pair((lo >> 24) | ((uint32_t)hi << 8), fixed);
}

#undef HC_TILE_INLINE
