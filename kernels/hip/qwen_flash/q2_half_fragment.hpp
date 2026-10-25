// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private Q2_K palette reconstruction; the selected native template is intact.
#ifndef LIE_QWEN_Q2_HALF_FRAGMENT_HPP
#define LIE_QWEN_Q2_HALF_FRAGMENT_HPP
#include "f16_math.hpp"

namespace lie::qwen_hip::q2_half_fragment {

// Each half-wave reconstructs one K16 group, using exactly the original F32
// affine and F16 rounding. Exchange the rounded words to satisfy the existing
// duplicated wave32 WMMA layout. Neither operand values nor K order changes.
__device__ __forceinline__ void Decode(const uint4 raw, const float* affine,
                                      int half_id, f16_math::v16h& a_lo,
                                      f16_math::v16h& a_hi) {
  const float d = affine[0], bias = affine[1];
  const uint2 values = make_uint2(
      __builtin_bit_cast(std::uint32_t,
                         __floats2half2_rn(fmaf(0.0F, d, bias),
                                           fmaf(1.0F, d, bias))),
      __builtin_bit_cast(std::uint32_t,
                         __floats2half2_rn(fmaf(2.0F, d, bias),
                                           fmaf(3.0F, d, bias))));
  const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  std::uint32_t own[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto lo =
        (__builtin_amdgcn_perm(words[i], words[i], 0x01010000U) << 1U) |
        0x01000100U;
    const auto hi =
        (__builtin_amdgcn_perm(words[i], words[i], 0x03030202U) << 1U) |
        0x01000100U;
    own[2 * i] = __builtin_amdgcn_perm(values.y, values.x, lo);
    own[2 * i + 1] = __builtin_amdgcn_perm(values.y, values.x, hi);
  }
  std::uint32_t lo[8], hi[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto peer = __builtin_amdgcn_permlanex16(
        own[i], own[i], 0x76543210U, 0xFEDCBA98U, false, false);
    lo[i] = half_id == 0 ? own[i] : peer;
    hi[i] = half_id == 0 ? peer : own[i];
  }
  __builtin_memcpy(&a_lo, lo, 32);
  __builtin_memcpy(&a_hi, hi, 32);
}

}  // namespace lie::qwen_hip::q2_half_fragment
#endif
