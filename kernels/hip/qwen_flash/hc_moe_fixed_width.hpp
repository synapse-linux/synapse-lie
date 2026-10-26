// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private width specialization of the qualified register-even numerical body.
// The borrowing contract already requires hidden2560; no arithmetic is copied.
#ifndef LIE_HIP_QWEN_HC_MOE_FIXED_WIDTH_HPP
#define LIE_HIP_QWEN_HC_MOE_FIXED_WIDTH_HPP
#include "hc_moe_register_even.hpp"
namespace lie::qwen_hip::hc {
__global__ void HcMoeHalfFixedWidthKernel(
    float *res, const __half *expert_out, const float *weights,
    const float *shared_out, const float *gate, std::uint32_t gate_stride,
    std::uint32_t used, const float *inject, std::uint32_t inject_parts,
    const float *gamma, float *norm_scales, std::uint32_t runtime_hidden,
    float eps, __half *norm_half, const float *next_inject_w,
    float *next_inject) {
  constexpr std::uint32_t hidden = 2560;
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
// Keep the native reciprocal evaluation; only integer indexing is specialized.
#define LIE_HC_MOE_RUNTIME_NORM_WIDTH runtime_hidden
  static_assert(kThreads == 256);
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_RUNTIME_NORM_WIDTH
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
}  // namespace lie::qwen_hip::hc
#endif
