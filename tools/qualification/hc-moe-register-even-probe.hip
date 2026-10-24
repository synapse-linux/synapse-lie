// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One private data-delivery change over the selected native MoE HC fusion.
#include "../../kernels/hip/qwen_flash/hc_deferred.hpp"
#include "../../kernels/hip/qwen_flash/hc_moe_register_even_map.h"
#include "hc-moe-register-even-probe.h"

namespace lie::qwen_hip::hc {
__global__ void HcMoeHalfRegisterEvenKernel(
    float *res, const __half *expert_out, const float *weights,
    const float *shared_out, const float *gate, std::uint32_t gate_stride,
    std::uint32_t used, const float *inject, std::uint32_t inject_parts,
    const float *gamma, float *norm_scales, std::uint32_t hidden, float eps,
    __half *norm_half, const float *next_inject_w, float *next_inject) {
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
  static_assert(kThreads == 256);
#include "../../kernels/hip/qwen_flash/hc_moe_half_body.inc"
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
}  // namespace lie::qwen_hip::hc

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
