// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_HC_NORM_HPP
#define LIE_HIP_QWEN_HC_NORM_HPP
#include "f16_math.hpp"
namespace lie::qwen_hip::hc {
using namespace f16_math;
// SPDX-License-Identifier: MIT
// Retained official-Gufo-derived numerical experiment; MoE only.
// No ordinary deferred producer or Q8 consumer is selected.
__device__ __forceinline__ float4 DeferredHcNormValue(float4 residual,
                                                      float scale,
                                                      float4 gamma) {
  float4 n{__fmul_rn(residual.x, __fmul_rn(scale, gamma.x)),
           __fmul_rn(residual.y, __fmul_rn(scale, gamma.y)),
           __fmul_rn(residual.z, __fmul_rn(scale, gamma.z)),
           __fmul_rn(residual.w, __fmul_rn(scale, gamma.w))};
  asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
  return n;
}

__device__ __forceinline__ float4 LoadDeferredHcNorm(
    const float* residual, const float* scales, const float* gamma,
    std::size_t token, unsigned stream, std::size_t hidden, std::size_t h) {
  return DeferredHcNormValue(
      Load4(residual + (token * 4 + stream) * hidden + h),
      scales[token * 4 + stream], Load4(gamma + stream * hidden + h));
}

}
#endif
