// SPDX-License-Identifier: MIT
#pragma once

namespace lie::qwen_hip {
__device__ __forceinline__ float4 ApplyResidual4(float4 residual, float4 block, float weight) {
  float4 updated{__fmaf_rn(weight,block.x,residual.x), __fmaf_rn(weight,block.y,residual.y),
                 __fmaf_rn(weight,block.z,residual.z), __fmaf_rn(weight,block.w,residual.w)};
  // Preserve the F32 rounding of the omitted store before later arithmetic.
  asm("" : "+v"(updated.x), "+v"(updated.y), "+v"(updated.z), "+v"(updated.w));
  return updated;
}
}
