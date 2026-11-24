// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original BM256/BN128 and matched BM128/BN64 split/local K16 chains.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-local-chains-probe.h"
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
__launch_bounds__(512) __global__ void HcMixDeferredLocalMatchedKernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_LOCAL_CHAINS 2
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_LOCAL_CHAINS
}
__launch_bounds__(256) __global__ void HcMixDeferredLocalChainsKernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,std::size_t batch,std::size_t m,std::size_t k,
    const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_scales,const float* norm_gamma) {
#define LIE_QUALIFY_HC_LOCAL_CHAINS 1
#include "../../kernels/hip/qwen_flash/hc_mix_deferred_body.inc"
#undef LIE_QUALIFY_HC_LOCAL_CHAINS
}
}
extern "C" void *lie_qualify_hc_local_chains_function(unsigned arm) {
  using namespace lie::qwen_hip::hc;
  switch (arm) {
    case LIE_HCL_NATIVE: return reinterpret_cast<void*>(HcMixDeferredNormKernel);
    case LIE_HCL_MATCHED_TILE: return reinterpret_cast<void*>(HcMixDeferredLocalMatchedKernel);
    case LIE_HCL_LOCAL: return reinterpret_cast<void*>(HcMixDeferredLocalChainsKernel);
    default: return nullptr;
  }
}
extern "C" bool lie_qualify_hc_local_chains(const lie_qwen_hmp_binding *b,
    unsigned arm, void *stream_handle) {
  if (arm >= LIE_HCL_ARMS || !lie_hc_deferred_surface_valid(b)) return false;
  using namespace lie::qwen_hip::hc;
  const auto f = [&](unsigned i) { return static_cast<float*>(b->span[i].data); };
  const auto *low = static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto *half = static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  const auto stream = static_cast<hipStream_t>(stream_handle);
  switch (arm) {
    case LIE_HCL_NATIVE:
      hipLaunchKernelGGL(HcMixDeferredNormKernel,dim3(16,40),dim3(512),0,stream,
          b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
          f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
      break;
    case LIE_HCL_MATCHED_TILE:
      hipLaunchKernelGGL(HcMixDeferredLocalMatchedKernel,dim3(32,80),dim3(512),0,stream,
          b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
          f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
      break;
    case LIE_HCL_LOCAL:
      hipLaunchKernelGGL(HcMixDeferredLocalChainsKernel,dim3(32,80),dim3(256),0,stream,
          b->span[LIE_QWEN_HMP_UP].data,low,f(LIE_QWEN_HMP_MIX),2048,10240,320,
          f(LIE_QWEN_HMP_NORM),half,nullptr,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
      break;
  }
  return hipGetLastError() == hipSuccess;
}
