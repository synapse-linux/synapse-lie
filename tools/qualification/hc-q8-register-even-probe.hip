// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One delivery axis over the current normalized-view producer. Numerical
// body and producer/consumer permutation are shared with qualified owners.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "../../kernels/hip/qwen_flash/hc_q8_register_even.hpp"
#include "hc-q8-register-even-probe.h"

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
