/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_READONLY_ROUTES_H
#define LIE_CUDA_SPARK_IQ2_READONLY_ROUTES_H
#include <stdint.h>
#ifdef __CUDACC__
#define LIE_IQ2_ROUTE_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_IQ2_ROUTE_INLINE static inline
#endif
/* Same per-row predicate as the retained CTA materialization. The original
 * item/count/span producer and C17 loan checks precede these borrowed views. */
LIE_IQ2_ROUTE_INLINE uint32_t lie_iq2_readonly_row_active(
    uint32_t count,uint32_t limit,uint32_t row) {
    return row<count&&row<limit;
}
LIE_IQ2_ROUTE_INLINE uint64_t lie_iq2_readonly_member_index(
    uint32_t first,uint32_t row) {
    return (uint64_t)first+row;
}
#undef LIE_IQ2_ROUTE_INLINE
#endif
