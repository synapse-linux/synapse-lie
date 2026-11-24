// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original Q8_0/F16/F32 SSM algorithm with a private128x128 wave partition.
#include "/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-q8-tile128-probe.h"

namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=128,int BN=128,int BK=2,int WM=4,int WN=2,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
    bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmQ8Tile128Kernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half> *xn=nullptr,
    __half *mixed_half=nullptr,void *mixed_q8=nullptr,const float *conv_w=nullptr,
    float *conv_out=nullptr,AttentionProjectionOutput attention={}) {
  constexpr int AddressMode=1;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_TILE128_QUALIFIER 1
#include "/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_Q8_TILE128_QUALIFIER
#undef LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#include "ssm-q8-tile128-entry.inc"
