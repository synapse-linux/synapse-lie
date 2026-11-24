/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_B_PINGPONG_MAP_H
#define LIE_QUALIFICATION_SSM_B_PINGPONG_MAP_H
#if defined(__HIPCC__)
#define LIE_SSM_B_INLINE static __host__ __device__ inline
#else
#define LIE_SSM_B_INLINE static inline
#endif
/* The private binding fixes K32 blocks per stage to two. Four slots occupy
 * two complete original B panels. Only the already-retired panel is reused. */
LIE_SSM_B_INLINE unsigned lie_ssm_b_pingpong_slot(unsigned k_begin,
                                               unsigned k32) {
  return ((k_begin / 2) & 1u) * 2 + k32;
}
#undef LIE_SSM_B_INLINE
#endif
