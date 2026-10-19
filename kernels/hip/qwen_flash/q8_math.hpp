// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_Q8_MATH_HPP
#define LIE_HIP_QWEN_Q8_MATH_HPP
#include <hip/hip_fp16.h>
#include <cstdint>
#include "../quantized_formats.hpp"
namespace lie::qwen_hip::q8_math {
using Q8_0Block=::lie::hip_formats::block_q8_0;
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

}
#endif
