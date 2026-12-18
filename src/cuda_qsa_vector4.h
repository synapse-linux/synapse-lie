/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_VECTOR4_H
#define LIE_CUDA_QSA_VECTOR4_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_QSA_VEC_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_QSA_VEC_INLINE static inline
#endif
/* Four consecutive keys per lane, with masked scalar tails. No padding reads
 * are necessary. Non-vector-aligned loans retain the original packed filter. */
LIE_QSA_VEC_INLINE unsigned lie_qsa_vector4_eligible(uintptr_t scores,uintptr_t norms,unsigned stride) {
    return scores&&norms&&stride&&!(stride&3u)&&!((scores|norms)&15u);
}
LIE_QSA_VEC_INLINE unsigned lie_qsa_vector4_key(unsigned base,unsigned thread,unsigned item) {
    return base+thread*4u+item;
}
#undef LIE_QSA_VEC_INLINE
#endif
