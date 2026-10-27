// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_HC_MOE_WAVE_SCALE_HPP
#define LIE_HIP_QWEN_HC_MOE_WAVE_SCALE_HPP
// Private reuse of the selected Q8 final-scale ownership in the MoE producer.
// Original runtime denominator,rounding,reductions and all4barriers retained.
#include "hc_moe_register_even.hpp"
namespace lie::qwen_hip::hc {
__global__ void HcMoeHalfWaveScaleKernel(
    float *res, const __half *expert_out, const float *weights,
    const float *shared_out, const float *gate, std::uint32_t gate_stride,
    std::uint32_t used, const float *inject, std::uint32_t inject_parts,
    const float *gamma, float *norm_scales, std::uint32_t hidden, float eps,
    __half *norm_half, const float *next_inject_w, float *next_inject) {
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
  static_assert(kThreads == 256);
#define LIE_HC_MOE_WAVE_SCALE_PRIVATE 1
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_WAVE_SCALE_PRIVATE
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
}  // namespace lie::qwen_hip::hc

#endif
