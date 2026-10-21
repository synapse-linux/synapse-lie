// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "../../kernels/hip/qwen_flash/f16_projection.hip"
#include "hc-mix-parallel-probe.h"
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
extern "C" bool lie_qualify_hc_mix_parallel(const lie_qwen_hmp_binding* b,
    bool candidate, void* stream_handle) {
  if (!lie_qwen_hmp_valid(b)) return false;
  using namespace lie::qwen_hip;
  const auto s=static_cast<hipStream_t>(stream_handle);
  const auto f=[&](unsigned i) { return static_cast<float*>(b->span[i].data); };
  auto* half=static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  auto* low=static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto* w=b->span[LIE_QWEN_HMP_UP].data;
  void* q=b->q8 ? b->span[LIE_QWEN_HMP_Q8].data : nullptr;
  const dim3 grid((b->rows+127)/128,40);
  if (candidate) {
    return lie_hip_qwen_hc_mix_parallel(b,stream_handle);
  } else if (b->deferred) {
    hipLaunchKernelGGL(hc::HcMixDeferredNormKernel,grid,dim3(512),0,s,w,
        low,f(LIE_QWEN_HMP_MIX),b->rows,10240,320,f(LIE_QWEN_HMP_NORM),half,q,
        f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  } else {
    hipLaunchKernelGGL((f16_projection::DenseF16GEMMKernel<256,128,1,4,2,8,
        true,false,false,true,true>),grid,dim3(512),0,s,w,low,f(LIE_QWEN_HMP_MIX),
        b->rows,10240,320,f(LIE_QWEN_HMP_NORM),half,q);
  }
  return hipGetLastError()==hipSuccess;
}
