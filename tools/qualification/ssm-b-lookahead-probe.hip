// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Exact current normal numerical TU plus one isolated LDS B-fragment lookahead.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "../../kernels/hip/qwen_flash/hc_up_panel_layout.h"
#include "ssm-b-lookahead-native-hc-declaration.inc"
#include "ssm-b-lookahead-probe.h"
extern "C" const void *lie_qualify_ssm_retained_hc_function() {
  return reinterpret_cast<const void *>(lie::qwen_hip::f16_projection::HcQ8NormViewPanelMix<>);
}
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
    bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmBLookaheadKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half> *xn=nullptr,
    __half *mixed_half=nullptr,void *mixed_q8=nullptr,const float *conv_w=nullptr,
    float *conv_out=nullptr,AttentionProjectionOutput attention={}) {
  constexpr int AddressMode=2;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER 1
#define LIE_QWEN_SSM_LDS_SLOT(k32,row,word) lie_ssm_lds_colour(k32,row,word)
#include "ssm-b-lookahead-body.inc"
#undef LIE_QWEN_SSM_LDS_SLOT
#undef LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#include "ssm-grid4-fixed-entry.inc"
#include "ssm-b-lookahead-entry.inc"
