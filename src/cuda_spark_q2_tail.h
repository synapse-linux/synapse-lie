/* SPDX-License-Identifier: MIT */
/* Original Q2_K packed view:128-byte headers,160-byte K16 planes. */
#ifndef LIE_CUDA_SPARK_Q2_TAIL_H
#define LIE_CUDA_SPARK_Q2_TAIL_H
#include <stdint.h>
enum {
    LIE_SPARK_Q2_PACK_TILE_BYTES=2688u,
    LIE_SPARK_Q2_TAIL_BLOCK=2u,
    LIE_SPARK_Q2_TAIL_PREFIX_BYTES=128u+8u*160u,
    LIE_SPARK_Q2_TAIL_CHUNKS=LIE_SPARK_Q2_TAIL_PREFIX_BYTES/16u
};
#if defined(__CUDACC__)
#define LIE_Q2_TAIL_HD __host__ __device__
#else
#define LIE_Q2_TAIL_HD
#endif
/* Compact copy ordinal, original shared/source row-tile stride retained. */
LIE_Q2_TAIL_HD static inline uint32_t lie_spark_q2_tail_offset(uint32_t chunk) {
    return (chunk/LIE_SPARK_Q2_TAIL_CHUNKS)*LIE_SPARK_Q2_PACK_TILE_BYTES+
        (chunk%LIE_SPARK_Q2_TAIL_CHUNKS)*16u;
}
#undef LIE_Q2_TAIL_HD
#endif
