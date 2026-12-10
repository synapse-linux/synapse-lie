/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q2_ROW_TILES_H
#define LIE_CUDA_SPARK_Q2_ROW_TILES_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_Q2_ROWS_HD __host__ __device__
#else
#define LIE_Q2_ROWS_HD
#endif
/* Route items remain64-wide. Zero and oversized counts retain the parent's
 * empty/clamped row semantics; these functions only choose a math tile. */
static LIE_Q2_ROWS_HD inline uint32_t lie_spark_q2_row_bucket(uint32_t count) {
    return count<=16u?16u:count<=32u?32u:count<=48u?48u:64u;
}
static LIE_Q2_ROWS_HD inline uint32_t lie_spark_q2_row_shared(uint32_t rows) {
    return 21504u+rows*128u;
}
#undef LIE_Q2_ROWS_HD
#endif
