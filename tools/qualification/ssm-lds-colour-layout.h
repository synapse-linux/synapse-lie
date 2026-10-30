/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_LDS_COLOUR_LAYOUT_H
#define LIE_QUALIFICATION_SSM_LDS_COLOUR_LAYOUT_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_SSM_COLOUR_HD __host__ __device__
#else
#define LIE_SSM_COLOUR_HD
#endif
/* Private BK2/BM256/BN128 address permutation,not a hardware-speed claim.
 * K32 colour rotates the existing four 16-byte slots within each row. */
LIE_SSM_COLOUR_HD static inline uint32_t lie_ssm_lds_colour(
    uint32_t k32,uint32_t row,uint32_t word) {
  return word ^ ((row >> 1) & 3u) ^ ((k32 & 1u) << 1);
}
#undef LIE_SSM_COLOUR_HD
#endif
