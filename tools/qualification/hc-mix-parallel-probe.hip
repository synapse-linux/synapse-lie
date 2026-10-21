// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "../../kernels/hip/qwen_flash/f16_projection.hip"
#include "hc-mix-parallel-probe.h"
namespace lie::qwen_hip::f16_projection {
namespace {
template<bool kDeferredNorm>
__launch_bounds__(512) __global__ void HcMixParallelKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const float* xn, __half* mixed_half, void* mixed_q8,
    const float* norm_scales, const float* norm_gamma) {
  constexpr int BM=256, BN=128, BK=1, WM=4, WN=2, kRowGroup=8;
  constexpr bool kHcMix=true, kSsmConv=false, kAttention=false,
      kHalfWeights=true, kHcUpChains=true, kSsmScratchReuse=false,
      kPreparedSsmWeights=false, kSsmSlidingEpilogue=false;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_HC_PARALLEL_EPILOGUE 1
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_HC_PARALLEL_EPILOGUE
#undef LIE_QWEN_SSM_PLANAR
}
}
}
extern "C" void* lie_qualify_hc_mix_function(bool candidate,bool deferred) {
  using namespace lie::qwen_hip;
  if (candidate) {
    return deferred ? reinterpret_cast<void*>(f16_projection::HcMixParallelKernel<true>)
                    : reinterpret_cast<void*>(f16_projection::HcMixParallelKernel<false>);
  }
  return deferred ? reinterpret_cast<void*>(hc::HcMixDeferredNormKernel)
      : reinterpret_cast<void*>(f16_projection::DenseF16GEMMKernel<256,128,1,4,2,8,
          true,false,false,true,true>);
}
extern "C" bool lie_qualify_hc_mix_parallel(const lie_hmp_binding* b,
    bool candidate, void* stream_handle) {
  if (!lie_hmp_valid(b)) return false;
  using namespace lie::qwen_hip;
  const auto s=static_cast<hipStream_t>(stream_handle);
  const auto f=[&](unsigned i) { return static_cast<float*>(b->span[i].data); };
  auto* half=static_cast<__half*>(b->span[LIE_HMP_HALF].data);
  auto* low=static_cast<const __half*>(b->span[LIE_HMP_LOW].data);
  auto* w=b->span[LIE_HMP_UP].data;
  void* q=b->q8 ? b->span[LIE_HMP_Q8].data : nullptr;
  const dim3 grid((b->rows+127)/128,40);
  if (candidate) {
    if (b->deferred) {
      hipLaunchKernelGGL((f16_projection::HcMixParallelKernel<true>),grid,
          dim3(512),0,s,w,low,f(LIE_HMP_MIX),b->rows,10240,320,
          f(LIE_HMP_NORM),half,q,f(LIE_HMP_SCALES),f(LIE_HMP_GAMMA));
    } else {
      hipLaunchKernelGGL((f16_projection::HcMixParallelKernel<false>),grid,
          dim3(512),0,s,w,low,f(LIE_HMP_MIX),b->rows,10240,320,
          f(LIE_HMP_NORM),half,q,nullptr,nullptr);
    }
  } else if (b->deferred) {
    hipLaunchKernelGGL(hc::HcMixDeferredNormKernel,grid,dim3(512),0,s,w,
        low,f(LIE_HMP_MIX),b->rows,10240,320,f(LIE_HMP_NORM),half,q,
        f(LIE_HMP_SCALES),f(LIE_HMP_GAMMA));
  } else {
    hipLaunchKernelGGL((f16_projection::DenseF16GEMMKernel<256,128,1,4,2,8,
        true,false,false,true,true>),grid,dim3(512),0,s,w,low,f(LIE_HMP_MIX),
        b->rows,10240,320,f(LIE_HMP_NORM),half,q);
  }
  return hipGetLastError()==hipSuccess;
}
