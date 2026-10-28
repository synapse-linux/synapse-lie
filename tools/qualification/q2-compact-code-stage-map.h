/* SPDX-License-Identifier: MIT */
#ifndef LIE_Q2_COMPACT_CODE_STAGE_MAP_H
#define LIE_Q2_COMPACT_CODE_STAGE_MAP_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_Q2C_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_Q2C_INLINE static inline
#endif
/* Private BM128/BK2 transport. Callers prove row<128,chunk<2 and even kb<20.
 * These are integer addresses/bits,not a numerical model implementation. */
LIE_Q2C_INLINE uint32_t lie_q2_compact_code_slot(uint32_t row,uint32_t chunk) {
    return row*2u+(chunk^((row>>2u)&1u));
}
LIE_Q2C_INLINE uint32_t lie_q2_compact_code_word(uint32_t raw,
    uint32_t stage_kb,uint32_t kb) {
    return (raw>>(2u*((stage_kb+kb)&3u)))&UINT32_C(0x03030303);
}
#undef LIE_Q2C_INLINE
#endif
