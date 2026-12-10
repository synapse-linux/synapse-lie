/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q2_FRAGMENT_ROWS48_H
#define LIE_CUDA_SPARK_Q2_FRAGMENT_ROWS48_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_Q2_PAIR_ROWS_HD __host__ __device__
#else
#define LIE_Q2_PAIR_ROWS_HD
#endif
#if defined(__cplusplus)
#define LIE_Q2_PAIR_ROWS_CONSTEXPR constexpr
#else
#define LIE_Q2_PAIR_ROWS_CONSTEXPR
#endif
/* This selects an existing compiled math tile, not a raw item count. Do not
 * clamp invalid values or silently enable pairing for an unmeasured tile. */
static LIE_Q2_PAIR_ROWS_HD LIE_Q2_PAIR_ROWS_CONSTEXPR inline int
lie_spark_q2_fragment_rows48_paired(uint32_t tile_rows) {
    return tile_rows==16u||tile_rows==32u||tile_rows==48u;
}
#undef LIE_Q2_PAIR_ROWS_CONSTEXPR
#undef LIE_Q2_PAIR_ROWS_HD
#endif
