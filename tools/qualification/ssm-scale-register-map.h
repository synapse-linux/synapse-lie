/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_SCALE_REGISTER_MAP_H
#define LIE_QUALIFICATION_SSM_SCALE_REGISTER_MAP_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_SSM_SCALE_INLINE static __host__ __device__ inline
#else
#define LIE_SSM_SCALE_INLINE static inline
#endif
/* Native BM256/BN128/WM8/WN1 only: one feature row per lane.
 * The caller has already validated the complete native binding envelope. */
LIE_SSM_SCALE_INLINE uint64_t lie_ssm_scale_source_block(
    unsigned feature_block,unsigned tid,unsigned k_begin,unsigned k_block) {
    return ((uint64_t)feature_block+tid)*80+k_begin+k_block;
}
LIE_SSM_SCALE_INLINE unsigned lie_ssm_scale_source_lane(
    unsigned row_fragment,unsigned sub_lane) {
    return row_fragment*16+sub_lane;
}
/* Lossless packing of two existing 16-bit scale headers,not new quantization. */
LIE_SSM_SCALE_INLINE uint32_t lie_ssm_scale_pack_pair(uint16_t low,uint16_t high) {
    return (uint32_t)low|((uint32_t)high<<16);
}
LIE_SSM_SCALE_INLINE uint16_t lie_ssm_scale_unpack_pair(uint32_t bits,unsigned high) {
    return (uint16_t)(bits>>(16*high));
}
#undef LIE_SSM_SCALE_INLINE
#endif
