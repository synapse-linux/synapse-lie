/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_ROW_TILES_H
#define LIE_CUDA_SPARK_IQ2_ROW_TILES_H
#include <stdint.h>
enum { LIE_SPARK_IQ2_COLUMN_WM = 1u, LIE_SPARK_IQ2_COLUMN_WN = 8u };
#ifdef __CUDACC__
#define LIE_IQ2_ROW_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_IQ2_ROW_INLINE static inline
#endif
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_row_bucket(uint32_t count) {
    return count&&count<=64u?((count+15u)/16u)*16u:0u;
}
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_row_shared(uint32_t rows) {
    return rows==16u||rows==32u||rows==48u||rows==64u?rows*192u+7168u:0u;
}
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_row_threads(uint32_t rows) {
    return rows==64u?256u:rows==16u||rows==32u||rows==48u?128u:0u;
}
/* The compact M64 consumer already owns only49..64. Its companion retains
 * original M64 arithmetic for33..48, disjoint from both smaller consumers. */
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_large64_tail(uint32_t count) {
    return count>32u&&count<=48u;
}
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_large64_select(
    uint32_t rows,uint32_t hybrid32_ready,uint32_t compact64_ready) {
    return rows==2048u&&hybrid32_ready==1u&&compact64_ready==1u;
}
/* Match the measured native fixed geometry; padded-stride keys keep fallback.
 * Numerical fixtures may qualify smaller outer batches separately. */
LIE_IQ2_ROW_INLINE uint32_t lie_spark_iq2_fixed_rows_select(
    uint32_t rows,uint32_t n,uint32_t k,uint32_t top_k,uint32_t experts,
    uint32_t shared_expert_id,uint32_t stride,uint32_t ready) {
    return rows==2048u&&n==640u&&k==2560u&&top_k==11u&&experts==512u&&
        shared_expert_id==512u&&stride==2560u&&ready==1u;
}
#undef LIE_IQ2_ROW_INLINE
#endif
