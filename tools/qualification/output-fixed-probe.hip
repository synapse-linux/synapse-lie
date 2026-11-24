// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Reuse the independently pinned original Q8/F16 body/license through its
// existing normal TU. No Q8 raw-buffer variant, retile or numerical copy.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "output-fixed-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private complete output qualification requires gfx1151"
#endif
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=false,bool kAttention=false,bool kHalfWeights=false,
    bool kHcUpChains=false,bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
    bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void OutputFixedShapeKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y) {
    constexpr std::size_t batch=2048,runtime_m=2560,runtime_k=6144;
    const __half *xn=nullptr;__half *mixed_half=nullptr;void *mixed_q8=nullptr;
    const float *conv_w=nullptr;float *conv_out=nullptr;AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_PLANAR
}
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=false,bool kAttention=false,bool kHalfWeights=false,
    bool kHcUpChains=false,bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
    bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void OutputFullTileKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y) {
    constexpr std::size_t batch=2048,runtime_m=2560,runtime_k=6144;
    const __half *xn=nullptr;__half *mixed_half=nullptr;void *mixed_q8=nullptr;
    const float *conv_w=nullptr;float *conv_out=nullptr;AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#include "output-fixed-body.inc"
#undef LIE_QWEN_SSM_PLANAR
}
}
}
extern "C" const void *lie_qualify_output_fixed_kernel(unsigned variant) {
    using namespace lie::qwen_hip::f16_projection;
    if(variant==0)return reinterpret_cast<const void*>(DenseF16GEMMKernel<256,128,2,8,1>);
    if(variant==1)return reinterpret_cast<const void*>(OutputFixedShapeKernel<>);
    if(variant==2)return reinterpret_cast<const void*>(OutputFullTileKernel<>);
    return nullptr;
}
#include "output-fixed-entry.inc"
