// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_ROPE_HPP
#define LIE_HIP_QWEN_ROPE_HPP
#include "lie/qwen_device_rope.h"
#include <cstdint>
namespace lie::qwen_hip::rope {
using DeviceRope=lie_qwen_device_rope;
#if defined(__HIPCC__)
__device__ inline float LieRopeFrequency(const DeviceRope* rope, float theta,
                                        std::uint32_t pair, std::uint32_t dim) {
  if (rope && rope->lie_frequencies && rope->lie_rotary_dim == dim)
    return rope->lie_frequencies[pair];
  return powf(theta, -2.0F * static_cast<float>(pair) / static_cast<float>(dim));
}
__device__ inline void LieRopeScale(const DeviceRope* rope, float* sine, float* cosine) {
  if (rope && rope->lie_frequencies) {
    *sine *= rope->lie_attention;
    *cosine *= rope->lie_attention;
  }
}
/// [11,11,10] interleaved mRoPE, shared by both Qwen3.8 language trunks.
/// Physical positions continue to index KV, SSM, PLE and causal masks.
__device__ inline float RopePosition(const DeviceRope* rope,
                                     std::uint32_t physical,
                                     std::uint32_t pair) {
  if (rope == nullptr)
    return static_cast<float>(physical);
  if (physical >= rope->prefix_length) {
    return static_cast<float>(static_cast<std::int64_t>(physical) +
                              rope->delta);
  }
  const auto axis = pair % 3 == 1 && pair < 33   ? 1
                    : pair % 3 == 2 && pair < 30 ? 2
                                                 : 0;
  return static_cast<float>(rope->positions[physical * 3 + axis]);
}
#endif

}
#endif
