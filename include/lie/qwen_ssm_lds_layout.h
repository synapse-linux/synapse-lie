/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_LDS_LAYOUT_H
#define LIE_QWEN_SSM_LDS_LAYOUT_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_SSM_LAYOUT_HD __host__ __device__
#else
#define LIE_SSM_LAYOUT_HD
#endif
/* Qualified BM256/BN128/BK2 layout: permute four existing 16-byte slots.
 * Both cooperative stores and WMMA reads use the same K32 slab colour.
 * Payload bits, arithmetic, LDS allocation and synchronization are unchanged. */
LIE_SSM_LAYOUT_HD static inline uint32_t lie_ssm_lds_colour(
    uint32_t k32,uint32_t row,uint32_t word) {
    return word ^ ((row >> 1) & 3u) ^ ((k32 & 1u) << 1);
}
#undef LIE_SSM_LAYOUT_HD
#endif
