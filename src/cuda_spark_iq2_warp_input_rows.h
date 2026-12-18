/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_WARP_INPUT_ROWS_H
#define LIE_CUDA_SPARK_IQ2_WARP_INPUT_ROWS_H
#include <stdint.h>
#ifdef __CUDACC__
#define LIE_IQ2_INPUT_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_IQ2_INPUT_INLINE static inline
#endif
/* Lane l owns immutable input rows l and l+32. K128 packets request two
 * consecutive rows per warp: the bank choice is warp-uniform and every
 * shuffle executes with all32 lanes. These are indices, not model values. */
LIE_IQ2_INPUT_INLINE uint32_t lie_iq2_warp_input_bank(uint32_t row) {
    return row/32u;
}
LIE_IQ2_INPUT_INLINE uint32_t lie_iq2_warp_input_lane(uint32_t row) {
    return row%32u;
}
#undef LIE_IQ2_INPUT_INLINE
#endif
