// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private observation only;the selected numerical image is never patched.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "ssm-current-stages-probe.h"
#include "hc_up_panel_layout.h"
#include "ssm-current-native-hc-declaration.inc"
extern "C" const void *lie_qualify_current_retained_hc_function() {
 return reinterpret_cast<const void *>(lie::qwen_hip::f16_projection::HcQ8NormViewPanelMix<>);
}
namespace lie::qwen_hip::f16_projection {
namespace {
#include "ssm-current-issued-mark.hpp"
__device__ __forceinline__ void SsmCurrentStageMark(uint64_t *stamps,unsigned mark,
                                                size_t grid_x) {
  SsmCurrentIssuedStageMark<LIE_SSM_CURRENT_STAGE_MARKS,false,true>(stamps,mark,grid_x);
}
__launch_bounds__(32) __global__ void SsmCurrentClockScaleKernel(
    uint64_t *__restrict__ samples,uint32_t iterations) {
#include "clock-scale-body.inc"
}
template<bool FixedGrid=true,int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
    bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmCurrentStagesKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half> *xn,
    __half *mixed_half,void *mixed_q8,const float *conv_w,
    float *conv_out,AttentionProjectionOutput attention,uint64_t *__restrict__ stamps) {
  constexpr int AddressMode=2;
  static_assert(AddressMode==2 && BM==256 && BN==128 && BK==2 && WM==8 && WN==1);
  const size_t diagnostic_grid_x=(batch+127)/128;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER 1
#define LIE_QWEN_SSM_LDS_SLOT(k32,row,word) (FixedGrid ? lie_ssm_lds_colour(k32,row,word) : swizzle(row,word))
#include "ssm-current-stages-body.inc"
#undef LIE_QWEN_SSM_LDS_SLOT
#undef LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}
#include "ssm-current-stages-entry.inc"
