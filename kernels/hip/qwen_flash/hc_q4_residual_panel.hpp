// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#pragma once
#include "lie/qwen_hc_q4_residual.h"
#include "hc_q4_residual_math.hpp"

namespace lie::qwen_hip::f16_projection {
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcQ4ResidualPanelMix(const void* __restrict__ w,
    const __half* __restrict__ x,float* __restrict__ y,std::size_t batch,const float* xn,
    __half* mixed_half,void* mixed_q8,const float* norm_gamma,const float* norm_scales,
    const float* prior_out,const float* prior_weight) {
  static_assert(BM==256 && BN==128 && BK==1 && WM==4 && WN==2 &&
      kRowGroup==8 && kHcMix && !kSsmConv && !kAttention && kHalfWeights &&
      kHcUpChains && !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
  constexpr std::size_t runtime_m=10240,runtime_k=320;
  const float* conv_w=nullptr;
  float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_HC_Q4_DEFER_RESIDUAL_PANEL 1
#include "hc-up-panel-view-body.inc"
#undef LIE_HC_Q4_DEFER_RESIDUAL_PANEL
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_QWEN_SSM_PLANAR
}
}

extern "C" bool lie_hip_qwen_hc_q4_residual_mix(const lie_qwen_hqv_binding* b,
    const lie_qwen_hc_q4_residual* state,void* stream) {
  lie_qwen_f16_projection_plan plan{};
  if (!lie_qwen_hc_q4_residual_view_valid(b,state)||!state->pending||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,
          b->rows,10240,320,&plan)) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  hipLaunchKernelGGL((lie::qwen_hip::f16_projection::HcQ4ResidualPanelMix<>),
      dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,static_cast<hipStream_t>(stream),state->panel,
      static_cast<const __half*>(b->span[LIE_QWEN_HQV_LOW_HALF].data),
      f(LIE_QWEN_HQV_MIX),b->rows,f(LIE_QWEN_HQV_RES),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_MIX_HALF].data),b->span[LIE_QWEN_HQV_Q8].data,
      f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_SCALES),f(LIE_QWEN_HQV_BLOCK),
      static_cast<const float*>(state->weights.data));
  return hipGetLastError()==hipSuccess;
}
