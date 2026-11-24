// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One changed axis: typed32bit addressing of the original F16 activation loads.
#include "/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-input-buffer-probe.h"
#include "ssm-input-buffer-load.hpp"
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=4,int WN=2,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
    bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmInputBufferKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half> *xn=nullptr,
    __half *mixed_half=nullptr,void *mixed_q8=nullptr,const float *conv_w=nullptr,
    float *conv_out=nullptr,AttentionProjectionOutput attention={}) {
  constexpr int AddressMode=2;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER 1
#include "ssm-input-buffer-body.inc"
#undef LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#include "ssm-input-buffer-entry.inc"
