// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One qualified numerical definition shared by the component and model paths.
#pragma once
#include "hc_moe_register_even_map.h"

namespace lie::qwen_hip::hc {
__global__ void HcQ8NormViewRegisterEvenProducer(
    float *res, const float *block_out, const float *inject,
    std::uint32_t inject_parts, const float *gamma, float *xn,
    __half *norm_half, std::uint32_t hidden, float eps, const float *next_w,
    float *next_inject, float *norm_scales) {
  constexpr bool kWaveScale = true, kMaterialize = false;
#define LIE_HC_NEXT_INJECT 1
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_HC_Q8_REGISTER_EVEN_PRIVATE 1
#include "hc_combine_f32_half.inc"
#undef LIE_HC_Q8_REGISTER_EVEN_PRIVATE
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_HC_NEXT_INJECT
}
}  // namespace lie::qwen_hip::hc
