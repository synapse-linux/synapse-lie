/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_REGISTER_B_MAP_H
#define LIE_QUALIFICATION_SSM_REGISTER_B_MAP_H
#include <stdbool.h>
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_SSM_MAP_INLINE __host__ __device__ __forceinline__
#else
#define LIE_SSM_MAP_INLINE static inline
#endif
/* Private BM256/BN128/BK2 fragment map. Callers own the fixed tile/K
 * envelope. A false tail leaves offset unchanged and must produce zero.
 * This addresses existing half words; it never changes their representation. */
LIE_SSM_MAP_INLINE bool lie_ssm_register_b_offset(uint32_t token_base,
    uint32_t token_tile,uint32_t sub_lane,uint32_t k_stage,
    uint32_t k_fragment,uint64_t rows,uint64_t *offset) {
  const uint64_t token=(uint64_t)token_base+token_tile*16u+sub_lane;
  if(token>=rows)return false;
  *offset=token*2560u+((uint64_t)k_stage+k_fragment)*32u;
  return true;
}
#undef LIE_SSM_MAP_INLINE
#endif
