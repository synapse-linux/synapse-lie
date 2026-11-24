// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One private data-delivery change over the selected native MoE HC fusion.
#include "../../kernels/hip/qwen_flash/hc_moe_register_even.hpp"
#include "hc-moe-register-even-probe.h"


extern "C" const void *lie_qualify_hc_moe_register_even_kernel(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate ? reinterpret_cast<const void *>(HcMoeHalfRegisterEvenKernel)
                   : reinterpret_cast<const void *>(HcMoeHalfNextInjectKernel);
}

extern "C" bool lie_qualify_hc_moe_register_even(
    const lie_hmn_binding *b, bool candidate, void *stream) {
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
  if (candidate) launch(HcMoeHalfRegisterEvenKernel);
  else launch(HcMoeHalfNextInjectKernel);
  return hipGetLastError() == hipSuccess;
}
