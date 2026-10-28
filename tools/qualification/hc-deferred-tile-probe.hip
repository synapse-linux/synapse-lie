// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private BM128 against actual native BM256;both keep the full original ABI.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-deferred-tile-probe.h"
namespace lie::qwen_hip::hc {
__launch_bounds__(512) __global__ void HcMixDeferredTile128Kernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_DEFERRED_BM128 1
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_DEFERRED_BM128
}
}
extern "C" void* lie_qualify_hc_deferred_tile_function(bool candidate) {
  using namespace lie::qwen_hip::hc;
  return candidate ? reinterpret_cast<void*>(HcMixDeferredTile128Kernel)
                   : reinterpret_cast<void*>(HcMixDeferredNormKernel);
}
extern "C" bool lie_qualify_hc_deferred_tile(const lie_qwen_hmp_binding* b,
    bool candidate,void* stream_handle) {
  if(!lie_hc_deferred_surface_valid(b))return false;
  using namespace lie::qwen_hip::hc;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  const auto* low=static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto* half=static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  const auto stream=static_cast<hipStream_t>(stream_handle);
  if(candidate) {
    hipLaunchKernelGGL(HcMixDeferredTile128Kernel,dim3(16,80),dim3(512),0,stream,
        b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
        f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  } else {
    hipLaunchKernelGGL(HcMixDeferredNormKernel,dim3(16,40),dim3(512),0,stream,
        b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
        f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  }
  return hipGetLastError()==hipSuccess;
}
