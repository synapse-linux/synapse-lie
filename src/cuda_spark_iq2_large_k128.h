/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_LARGE_K128_H
#define LIE_CUDA_SPARK_IQ2_LARGE_K128_H
#include <stdint.h>
/* Two original compressed K128 banks; no decoded/persistent weight plane. */
enum {
    LIE_IQ2_LARGE_K128_K = 128u,
    LIE_IQ2_LARGE_K128_PAYLOAD_BYTES = 8192u,
    LIE_IQ2_LARGE_K128_SHARED_BYTES = 50176u
};
#ifdef __CUDACC__
#define LIE_IQ2_K128_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_IQ2_K128_INLINE static inline
#endif
LIE_IQ2_K128_INLINE uint32_t lie_iq2_k128_header_slot(uint32_t index) {
    return (index / 2u) % 2u;
}
LIE_IQ2_K128_INLINE uint32_t lie_iq2_k128_payload_slot(uint32_t index) {
    return index % 2u;
}
/* at enumerates 512 distinct aligned 16-byte transfers across four K32s. */
LIE_IQ2_K128_INLINE uint64_t lie_iq2_k128_source_offset(uint32_t column_tile,
    uint32_t blocks_k, uint32_t index, uint32_t at) {
    const uint32_t quarter = at / 128u, tile = (at % 128u) / 32u;
    return ((uint64_t)(column_tile + tile) * blocks_k + index / 2u) * 4224u +
        128u + ((index % 2u) * 4u + quarter) * 512u + (at % 32u) * 16u;
}
LIE_IQ2_K128_INLINE uint32_t lie_iq2_k128_payload_offset(uint32_t index,
    uint32_t at) {
    return lie_iq2_k128_payload_slot(index) * 8192u + (at / 128u) * 2048u +
        ((at % 128u) / 32u) * 512u + (at % 32u) * 16u;
}
LIE_IQ2_K128_INLINE uint32_t lie_iq2_k128_shared_bytes(uint32_t rows) {
    return 2u * rows * 128u * 2u + 2u * 512u + 2u * 8192u;
}
#undef LIE_IQ2_K128_INLINE
#endif
