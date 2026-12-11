/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_INTERVAL_PREFIX_H
#define LIE_CUDA_QSA_INTERVAL_PREFIX_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_QSA_PREFIX_INLINE static __device__ __forceinline__
#else
#define LIE_QSA_PREFIX_INLINE static inline
#endif
/* Private scratch codec, not model quantization. lower_key is the original
 * ordered F32 lower-bound key; upper_bits is a nonnegative F32 upper endpoint
 * (including +infinity or either zero). Invalid endpoints use full fallback.
 * The original radix cut has16 low zero bits. Those discarded bits therefore
 * cannot change inclusive upper>=cut or the two-byte lower histogram. */
LIE_QSA_PREFIX_INLINE uint32_t lie_cuda_qsa_interval_pack(uint32_t lower_key,
                                                       uint32_t upper_bits) {
    const uint32_t upper_key=(upper_bits&UINT32_C(0x7fffffff))?
        upper_bits|UINT32_C(0x80000000):UINT32_C(0x80000000);
    return (upper_key&UINT32_C(0xffff0000))|(lower_key>>16);
}
LIE_QSA_PREFIX_INLINE uint32_t lie_cuda_qsa_interval_lower(uint32_t packed) {
    return packed&UINT32_C(65535);
}
LIE_QSA_PREFIX_INLINE uint32_t lie_cuda_qsa_interval_upper(uint32_t packed) {
    return packed>>16;
}
#undef LIE_QSA_PREFIX_INLINE
#endif
