// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One delivery axis over the current normalized-view producer. Numerical
// body and producer/consumer permutation are shared with qualified owners.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "../../kernels/hip/qwen_flash/hc_moe_register_even_map.h"
#include "hc-q8-register-even-probe.h"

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
#include "../../kernels/hip/qwen_flash/hc_combine_f32_half.inc"
#undef LIE_HC_Q8_REGISTER_EVEN_PRIVATE
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_HC_NEXT_INJECT
}
}  // namespace lie::qwen_hip::hc

extern "C" const void *lie_qualify_hc_q8_register_even_function(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate
      ? reinterpret_cast<const void *>(HcQ8NormViewRegisterEvenProducer)
      : reinterpret_cast<const void *>(HcQ8NormViewProducer<false>);
}

extern "C" bool lie_qualify_hc_q8_register_even_produce(
    const lie_qwen_hqv_binding *b, bool candidate, float eps, void *stream) {
  // Validate before inspecting the descriptor or enqueueing either arm.
  if (!lie_qwen_hqv_valid(b) || !__builtin_isfinite(eps) || eps <= 0)
    return false;
  if (!candidate) return lie_hip_qwen_hc_q8_norm_view_produce(b, eps, stream);
  const auto f = [&](unsigned i) {
    return static_cast<float *>(b->span[i].data);
  };
  hipLaunchKernelGGL(lie::qwen_hip::hc::HcQ8NormViewRegisterEvenProducer,
      dim3(b->rows), dim3(256), 0, static_cast<hipStream_t>(stream),
      f(LIE_QWEN_HQV_RES), f(LIE_QWEN_HQV_BLOCK), f(LIE_QWEN_HQV_INJECT), 3,
      f(LIE_QWEN_HQV_GAMMA), f(LIE_QWEN_HQV_NORMAL),
      static_cast<__half *>(b->span[LIE_QWEN_HQV_NORM_HALF].data), 2560, eps,
      f(LIE_QWEN_HQV_NEXT_W), f(LIE_QWEN_HQV_NEXT), f(LIE_QWEN_HQV_SCALES));
  return hipGetLastError() == hipSuccess;
}
