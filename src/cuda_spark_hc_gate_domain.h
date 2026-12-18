/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_HC_GATE_DOMAIN_H
#define LIE_CUDA_SPARK_HC_GATE_DOMAIN_H
#include <stdint.h>
enum { LIE_HC_GATE_LO=0x3b00u,LIE_HC_GATE_HI=0x4300u,
    LIE_HC_GATE_SIDE=2048u,LIE_HC_GATE_VALUES=4096u,LIE_HC_GATE_BYTES=8192u };
#define LIE_HC_GATE_LITERAL UINT32_C(0x40000000)
#define LIE_HC_GATE_NAN UINT32_C(0x80000000)
#ifdef __CUDACC__
#define LIE_HC_GATE_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_HC_GATE_INLINE static inline
#endif
/* A table index, literal BF16 gate bits, or an original-NaN-path marker.
 * CPU range/index coverage is separate from exhaustive CUDA arithmetic parity. */
LIE_HC_GATE_INLINE uint32_t lie_spark_hc_gate_policy(uint16_t raw) {
    const uint32_t mag=raw&0x7fffu,sign=raw>>15u;
    if(mag>0x7f80u)return LIE_HC_GATE_NAN;
    if(mag<LIE_HC_GATE_LO)return LIE_HC_GATE_LITERAL|0x3f00u;
    if(mag>=LIE_HC_GATE_HI)return LIE_HC_GATE_LITERAL|(sign?0u:0x3f80u);
    return sign*LIE_HC_GATE_SIDE+mag-LIE_HC_GATE_LO;
}
/* Performance admission is only for the measured single-row decode regime. */
LIE_HC_GATE_INLINE int lie_spark_hc_gate_decode_eligible(uint32_t rows) {
    return rows==1u;
}
#undef LIE_HC_GATE_INLINE
#endif
