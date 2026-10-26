// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Compare the selected register-even body with compile-time hidden2560 only.
#include "../../kernels/hip/qwen_flash/hc_moe_fixed_width.hpp"
#include "hc-moe-fixed-width-probe.h"

extern "C" const void *lie_qualify_hc_moe_fixed_width_kernel(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate ? reinterpret_cast<const void *>(HcMoeHalfFixedWidthKernel)
                   : reinterpret_cast<const void *>(HcMoeHalfRegisterEvenKernel);
}

extern "C" bool lie_qualify_hc_moe_fixed_width(
    const lie_hmn_binding *b, bool candidate, void *stream) {
  // This validator rejects non-2560 widths before either entry is enqueued.
  if (!lie_hmn_plan(b)) return false;
  using namespace lie::qwen_hip::hc;
  const auto f = [&](unsigned i) {
    return static_cast<float *>(b->buffer[i].data);
  };
  const auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(b->rows), dim3(256), 0,
      static_cast<hipStream_t>(stream), f(LIE_HMN_RES),
      static_cast<const __half *>(b->buffer[LIE_HMN_EXPERT].data),
      f(LIE_HMN_WEIGHTS), f(LIE_HMN_SHARED), f(LIE_HMN_GATE), b->gate_stride,
      b->used, f(LIE_HMN_INJECT), b->parts, f(LIE_HMN_GAMMA),
      f(LIE_HMN_SCALES), b->hidden, 1.0e-6f,
      static_cast<__half *>(b->buffer[LIE_HMN_HALF].data),
      f(LIE_HMN_NEXT_W), f(LIE_HMN_NEXT));
  };
  if (candidate) launch(HcMoeHalfFixedWidthKernel);
  else launch(HcMoeHalfRegisterEvenKernel);
  return hipGetLastError() == hipSuccess;
}
