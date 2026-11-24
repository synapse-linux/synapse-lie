// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same original Q8/F16 operands, K16 arithmetic, convolution and tail/history.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-b-pingpong-probe.h"
#include "ssm-b-pingpong-map.h"
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
         bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmBPingpongKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    size_t batch,size_t runtime_m,size_t runtime_k,const float *conv_w,
    float *conv_out) {
  __half *xn=nullptr,*mixed_half=nullptr;void *mixed_q8=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_B_PINGPONG 1
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_B_PINGPONG
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#define LIE_SSM_ENTRY lie_qualify_ssm_b_pingpong
#define LIE_SSM_KERNEL DenseF16SsmBPingpongKernel
#include "ssm-probe-entry.inc"
#undef LIE_SSM_KERNEL
#undef LIE_SSM_ENTRY
