/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_K32_SCALE_CACHE_H
#define LIE_CUDA_SPARK_IQ2_K32_SCALE_CACHE_H
#include <stdint.h>
enum { LIE_IQ2_K32_SCALE_VALUES = 4 };
#if defined(__CUDACC__)
#define LIE_IQ2_SCALE_HD __host__ __device__
#else
#define LIE_IQ2_SCALE_HD
#endif
/* Original N128 MMA row ownership, two fragments and gate/up per lane.
 * This helper describes indexing, not warp communication or allocation. */
static LIE_IQ2_SCALE_HD inline uint32_t lie_spark_iq2_k32_scale_row(
    uint32_t wn,uint32_t j,uint32_t lane) {
    return wn*16u+j*8u+lane/4u;
}
#undef LIE_IQ2_SCALE_HD
#endif
