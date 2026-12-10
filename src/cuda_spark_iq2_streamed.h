/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_STREAMED_H
#define LIE_CUDA_SPARK_IQ2_STREAMED_H
#include <stdint.h>
/* Same original packed bytes: two full K256 header banks and three K32
 * payload banks alongside the unchanged three activation banks. */
enum {
    LIE_SPARK_IQ2_STREAM_ROWS=64u,LIE_SPARK_IQ2_STREAM_COLS=128u,
    LIE_SPARK_IQ2_STREAM_K=32u,LIE_SPARK_IQ2_STREAM_X_STAGES=3u,
    LIE_SPARK_IQ2_STREAM_HEADER_STAGES=2u,LIE_SPARK_IQ2_STREAM_PAYLOAD_STAGES=3u,
    LIE_SPARK_IQ2_STREAM_HEADER_BYTES=512u,LIE_SPARK_IQ2_STREAM_PAYLOAD_BYTES=2048u,
    LIE_SPARK_IQ2_STREAM_X_BYTES=12288u,LIE_SPARK_IQ2_STREAM_SHARED_BYTES=19456u
};
#ifdef __CUDACC__
#define LIE_IQ2_STREAM_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_IQ2_STREAM_INLINE static inline
#endif
LIE_IQ2_STREAM_INLINE uint64_t lie_spark_iq2_stream_block_index(
    uint32_t row_tile,uint32_t blocks_k,uint32_t k32_index) {
    return (uint64_t)row_tile*blocks_k+k32_index/8u;
}
LIE_IQ2_STREAM_INLINE uint64_t lie_spark_iq2_stream_block_offset(
    uint32_t row_tile,uint32_t blocks_k,uint32_t k32_index) {
    return lie_spark_iq2_stream_block_index(row_tile,blocks_k,k32_index)*4224u;
}
LIE_IQ2_STREAM_INLINE uint32_t lie_spark_iq2_stream_header_slot(uint32_t k32_index) {
    return (k32_index/8u)%2u;
}
LIE_IQ2_STREAM_INLINE uint32_t lie_spark_iq2_stream_payload_slot(uint32_t k32_index) {
    return k32_index%3u;
}
#undef LIE_IQ2_STREAM_INLINE
#endif
