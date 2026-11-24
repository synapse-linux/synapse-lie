// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Retain the qualified selected and prior-private functions byte-exact.
#include "hc-local-chains-probe.hip"
#include "hc-native-chains-probe.h"
namespace lie::qwen_hip::hc {
__launch_bounds__(512) __global__ void HcMixNativeChainRow16Kernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_NATIVE_CHAINS 1
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_NATIVE_CHAINS
}
__launch_bounds__(512) __global__ void HcMixNativeChainRow8Kernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_NATIVE_CHAINS 2
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_NATIVE_CHAINS
}
__launch_bounds__(512) __global__ void HcMixNativeChainRow4Kernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_NATIVE_CHAINS 3
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_NATIVE_CHAINS
}
}
extern "C" void *lie_qualify_hc_native_chains_function(unsigned arm) {
  using namespace lie::qwen_hip::hc;
  switch(arm) {
    case LIE_HNC_NATIVE:return reinterpret_cast<void*>(HcMixDeferredNormKernel);
    case LIE_HNC_ROW16:return reinterpret_cast<void*>(HcMixNativeChainRow16Kernel);
    case LIE_HNC_ROW8:return reinterpret_cast<void*>(HcMixNativeChainRow8Kernel);
    case LIE_HNC_ROW4:return reinterpret_cast<void*>(HcMixNativeChainRow4Kernel);
    default:return nullptr;
  }
}
extern "C" bool lie_qualify_hc_native_chains(const lie_qwen_hmp_binding *b,
    unsigned arm,void *stream_handle) {
  if(arm>=LIE_HNC_ARMS||!lie_hc_deferred_surface_valid(b))return false;
  const void *weights=b->span[LIE_QWEN_HMP_UP].data;
  const auto *low=static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto *mixed=static_cast<float*>(b->span[LIE_QWEN_HMP_MIX].data);
  std::size_t batch=2048,m=10240,k=320;
  const auto *norm=static_cast<const float*>(b->span[LIE_QWEN_HMP_NORM].data);
  auto *half=static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  void *q8=nullptr;
  const auto *scales=static_cast<const float*>(b->span[LIE_QWEN_HMP_SCALES].data);
  const auto *gamma=static_cast<const float*>(b->span[LIE_QWEN_HMP_GAMMA].data);
  void *args[]={&weights,&low,&mixed,&batch,&m,&k,&norm,&half,&q8,&scales,&gamma};
  return hipLaunchKernel(lie_qualify_hc_native_chains_function(arm),
      dim3(16,40),dim3(512),args,0,static_cast<hipStream_t>(stream_handle))==hipSuccess;
}
