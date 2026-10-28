// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private fixed caller surface over the actual selected deferred body.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-deferred-surface-probe.h"
namespace lie::qwen_hip::hc {
__launch_bounds__(512) __global__ void HcMixDeferredSurfaceKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, const float* xn, __half* mixed_half,
    const float* norm_scales, const float* norm_gamma) {
  constexpr std::size_t batch=2048, m=10240, k=320;
  void* const mixed_q8=nullptr;
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
}
}
extern "C" void* lie_qualify_hc_deferred_function(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate ? reinterpret_cast<void*>(HcMixDeferredSurfaceKernel)
                   : reinterpret_cast<void*>(HcMixDeferredNormKernel);
}
extern "C" bool lie_qualify_hc_deferred_surface(const lie_qwen_hmp_binding* b,
    bool candidate, void* stream_handle) {
  if (!lie_hc_deferred_surface_valid(b)) return false;
  using namespace lie::qwen_hip::hc;
  const auto f=[&](unsigned i) { return static_cast<float*>(b->span[i].data); };
  const auto* low=static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto* half=static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  const auto stream=static_cast<hipStream_t>(stream_handle);
  if (candidate) {
    hipLaunchKernelGGL(HcMixDeferredSurfaceKernel,dim3(16,40),dim3(512),0,stream,
        b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),
        f(LIE_QWEN_HMP_NORM),half,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  } else {
    hipLaunchKernelGGL(HcMixDeferredNormKernel,dim3(16,40),dim3(512),0,stream,
        b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
        f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  }
  return hipGetLastError()==hipSuccess;
}
