/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q2_ROUTE_WINDOW_H
#define LIE_CUDA_SPARK_Q2_ROUTE_WINDOW_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_Q2_ROUTE_HD __host__ __device__
#else
#define LIE_Q2_ROUTE_HD
#endif
/* The producer's immutable member loan outlives the consumer kernel. These
 * helpers select indices only; they own no route/state and do no forward. */
typedef struct { uint32_t offset,count,tile; } lie_spark_q2_route_window;
LIE_Q2_ROUTE_HD static inline uint32_t lie_spark_q2_route_active(
    lie_spark_q2_route_window window,uint32_t row) {
    const uint32_t at=window.offset+row;
    return at<window.count&&at<window.tile;
}
LIE_Q2_ROUTE_HD static inline uint32_t lie_spark_q2_route_member(
    lie_spark_q2_route_window window,const int32_t *members,uint32_t first,uint32_t row) {
    if(!lie_spark_q2_route_active(window,row))return 0u;
    const int32_t *entry=members+first+(window.offset+row);
#if defined(__CUDA_ARCH__)
    return (uint32_t)__ldg(entry);
#else
    return (uint32_t)*entry;
#endif
}
#undef LIE_Q2_ROUTE_HD
#endif
