// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Numerical source derives from the recorded official MIT Gufo projection.
// Only B operand delivery changes. Native entries remain the control.
#include "../../kernels/hip/qwen_flash/f16_projection.hip"
#include "ssm-register-b-probe.h"
#include "ssm-register-b-map.h"
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
         bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmRegisterBKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    size_t batch,size_t runtime_m,size_t runtime_k,const float *conv_w,
    float *conv_out) {
  __half *xn=nullptr,*mixed_half=nullptr;void *mixed_q8=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_REGISTER_B 1
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_REGISTER_B
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#define LIE_SSM_ENTRY lie_qualify_ssm_register_b
#define LIE_SSM_KERNEL DenseF16SsmRegisterBKernel
#include "ssm-probe-entry.inc"
#undef LIE_SSM_KERNEL
#undef LIE_SSM_ENTRY
