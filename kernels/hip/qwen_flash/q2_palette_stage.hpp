// SPDX-License-Identifier: MIT
// Exact original f783fedb-derived Q2_K affine palette, moved to its producer.
#ifndef LIE_Q2_PALETTE_STAGE_HPP
#define LIE_Q2_PALETTE_STAGE_HPP
#include "q2_palette_stage_map.h"
namespace lie::qwen_hip::routed::q2_palette_stage {
__device__ __forceinline__ uint2 Rounded(float d, float bias) {
  return make_uint2(
      __builtin_bit_cast(std::uint32_t,
          __floats2half2_rn(fmaf(0.0F, d, bias), fmaf(1.0F, d, bias))),
      __builtin_bit_cast(std::uint32_t,
          __floats2half2_rn(fmaf(2.0F, d, bias), fmaf(3.0F, d, bias))));
}
}
#endif
