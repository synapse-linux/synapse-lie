// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_SSM_CONV4_HPP
#define LIE_HIP_QWEN_SSM_CONV4_HPP
#include "scalar.hpp"
#include <hip/hip_runtime.h>

namespace lie::qwen_hip::scalar {
// Match the four-tap convolution's native F32 rounding order.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}
}
#endif
