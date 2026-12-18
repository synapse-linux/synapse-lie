/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_HC_GATE_LITERAL_DOMAIN_H
#define LIE_CUDA_SPARK_HC_GATE_LITERAL_DOMAIN_H
#include "cuda_spark_hc_gate_domain.h"
#ifdef __CUDACC__
#define LIE_HC_LITERAL_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_HC_LITERAL_INLINE static inline
#endif
/* Target-specific replacement of the exceptional class only. Saved GB10 /
 * CUDA13.3 original GPU output is 0x7fff for every one of the254 BF16 NaNs.
 * The finite table, its indices and literal values stay byte-identical.
 * This integer policy is not qualification of CUDA or another GPU target. */
LIE_HC_LITERAL_INLINE uint32_t lie_spark_hc_gate_literal_policy(uint16_t raw) {
    const uint32_t code=lie_spark_hc_gate_policy(raw);
    return code&LIE_HC_GATE_NAN?LIE_HC_GATE_LITERAL|0x7fffu:code;
}
#undef LIE_HC_LITERAL_INLINE
#endif
