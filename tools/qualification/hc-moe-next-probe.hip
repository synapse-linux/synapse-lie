// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-moe-next-probe.h"
extern "C" bool lie_qualify_hc_moe_next(const lie_hmn_binding *b, bool fused,
                                        void *stream) {
  if (!lie_hmn_plan(b)) return false;
  using namespace lie::qwen_hip::hc;
  auto *s = static_cast<hipStream_t>(stream);
  const auto f = [&](unsigned i) { return static_cast<float*>(b->buffer[i].data); };
  auto *expert = static_cast<const __half*>(b->buffer[LIE_HMN_EXPERT].data);
  auto *half = static_cast<__half*>(b->buffer[LIE_HMN_HALF].data);
  if (fused) {
    if (!lie_hip_qwen_hc_moe_next_inject(b,1.0e-6f,stream)) return false;
  } else {
    hipLaunchKernelGGL(HcCombineMoeHalfDeferredNormKernel,dim3(b->rows),dim3(256),0,s,
      f(LIE_HMN_RES),expert,f(LIE_HMN_WEIGHTS),f(LIE_HMN_SHARED),f(LIE_HMN_GATE),
      b->gate_stride,b->used,f(LIE_HMN_INJECT),3,f(LIE_HMN_GAMMA),
      f(LIE_HMN_SCALES),2560,1e-6f,half);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL((HcInjectDeferredNormKernel<float,false>),
      dim3(b->rows,3),dim3(256),0,s,f(LIE_HMN_RES),nullptr,f(LIE_HMN_NEXT_W),
      nullptr,f(LIE_HMN_NEXT),2560,f(LIE_HMN_SCALES),f(LIE_HMN_GAMMA));
  }
  return hipGetLastError() == hipSuccess;
}
