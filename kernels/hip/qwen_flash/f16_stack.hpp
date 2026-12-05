// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_F16_STACK_HPP
#define LIE_HIP_QWEN_F16_STACK_HPP
#include "scalar.hpp"

namespace lie::qwen_hip::small {
__device__ __forceinline__ float F16Stack2560Row(
    const __half* row_weights, const float* input, unsigned lane) {
  constexpr unsigned K = 2560;
  float acc = 0.0f;
  for (unsigned i = lane * 4; i < K; i += 128) {
    const auto words = *reinterpret_cast<const uint2*>(row_weights + i);
    const auto x = *reinterpret_cast<const float4*>(input + i);
    const __half2 lo = __builtin_bit_cast(__half2, words.x);
    const __half2 hi = __builtin_bit_cast(__half2, words.y);
    acc = __fmaf_rn(__half2float(__low2half(lo)), x.x, acc);
    acc = __fmaf_rn(__half2float(__high2half(lo)), x.y, acc);
    acc = __fmaf_rn(__half2float(__low2half(hi)), x.z, acc);
    acc = __fmaf_rn(__half2float(__high2half(hi)), x.w, acc);
  }
  return scalar::WaveSum(acc);
}
}
#endif
