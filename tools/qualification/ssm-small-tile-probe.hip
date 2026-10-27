// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private smaller-tile control and larger-K ablation over the same full body.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-small-tile-probe.h"

namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM,int BN,int BK,int WM,int WN,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmSmallTileKernel(
    const void* __restrict__ w,const __half* __restrict__ x,
    float* __restrict__ y,size_t batch,size_t runtime_m,size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half>* xn=nullptr,
    __half* mixed_half=nullptr,void* mixed_q8=nullptr,
    const float* conv_w=nullptr,float* conv_out=nullptr,
    AttentionProjectionOutput attention={}) {
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_SMALL_TILE 1
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_SMALL_TILE
#undef LIE_QWEN_SSM_PLANAR
}

}
}
#include "ssm-small-tile-entry.inc"
