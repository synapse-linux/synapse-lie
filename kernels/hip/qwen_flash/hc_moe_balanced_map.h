/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_HC_MOE_BALANCED_MAP_H
#define LIE_HIP_QWEN_HC_MOE_BALANCED_MAP_H
#if defined(__HIPCC__)
#define LIE_HBP_HD __host__ __device__
#else
#define LIE_HBP_HD
#endif
/* Hidden2560/256-thread ownership; C17 validates all borrowed spans. */
static inline LIE_HBP_HD unsigned lie_hbp_main(unsigned thread) {
  return thread * 8u;
}
static inline LIE_HBP_HD unsigned lie_hbp_tail(unsigned thread) {
  return 2048u + thread * 2u;
}
#undef LIE_HBP_HD
#endif
