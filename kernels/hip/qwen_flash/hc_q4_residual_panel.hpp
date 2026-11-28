// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#pragma once
#include "lie/qwen_hc_q4_residual.h"
#include "hc_q4_residual_math.hpp"

namespace lie::qwen_hip::f16_projection {
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false,
    bool kPublishMixedF32=true>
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

namespace lie::qwen_hip::hc {
using scalar::kThreads;
using scalar::WaveSum;

__global__ void HcInjectQ4NormOrdered(const float* residual, const float* weights,
    float* inject, const float* scales, const float* gamma) {
  constexpr std::uint32_t kHidden = 2560, kStreams = 4;
  constexpr std::size_t kWidth = kHidden * kStreams;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  const float* row = residual + static_cast<std::size_t>(t) * kWidth;
  float4 v[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * kHidden + i;
    v[s] = i < kHidden
        ? f16_projection::NormViewLoad4(row + idx, gamma + idx,
              scales[static_cast<std::size_t>(t) * kStreams + s])
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float dot = 0.0f;
    if (i < kHidden) {
      const float* w = weights + static_cast<std::size_t>(o) * kWidth + i;
      float4 q[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s)
        q[s] = f16_math::Load4(w + static_cast<std::size_t>(s) * kHidden);
      dot = hc_mix::HcInjectParentOrderedDot(v[0], v[1], v[2], v[3],
                                              q[0], q[1], q[2], q[3], o);
    }
    dot = WaveSum(dot);
    if (lane == 0) partial[o][wave] = dot;
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w)
      total += partial[threadIdx.x][w];
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}
}

static bool HcQ4ResidualMix(const lie_qwen_hqv_binding* b,
    const lie_qwen_hc_q4_residual* state,void* stream,bool publish_f32) {
  using lie::qwen_hip::f16_projection::HcQ4ResidualPanelMix;
  lie_qwen_f16_projection_plan plan{};
  const bool valid = b && b->rows == LIE_QWEN_Q4_TERMINAL_ROWS
      ? !publish_f32 && lie_qwen_hc_q4_terminal_view_valid(b, state)
      : lie_qwen_hc_q4_residual_view_valid(b, state);
  if (!valid||!state->pending||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,
          b->rows,10240,320,&plan)) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  const auto kernel = publish_f32 ? HcQ4ResidualPanelMix<>
      : HcQ4ResidualPanelMix<256,128,1,4,2,8,true,false,false,true,true,false,false,false,false>;
  hipLaunchKernelGGL(kernel,
      dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,static_cast<hipStream_t>(stream),state->panel,
      static_cast<const __half*>(b->span[LIE_QWEN_HQV_LOW_HALF].data),
      f(LIE_QWEN_HQV_MIX),b->rows,f(LIE_QWEN_HQV_RES),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_MIX_HALF].data),b->span[LIE_QWEN_HQV_Q8].data,
      f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_SCALES),f(LIE_QWEN_HQV_BLOCK),
      static_cast<const float*>(state->weights.data));
  return hipGetLastError()==hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_q4_residual_mix(const lie_qwen_hqv_binding* b,
    const lie_qwen_hc_q4_residual* state,void* stream) {
  return HcQ4ResidualMix(b,state,stream,true);
}

extern "C" bool lie_hip_qwen_hc_q4_residual_mix_packed_ffn(const lie_qwen_hqv_binding* b,
    const lie_qwen_hc_q4_residual* state,void* stream) {
  return HcQ4ResidualMix(b,state,stream,false);
}

extern "C" bool lie_hip_qwen_hc_q4_norm_mix(const void* up,const void* low,
    const lie_qwen_hc_norm_state* norm,const float* weights,float* mixed,
    void* mixed_half,float* inject,void* stream) {
  using namespace lie::qwen_hip::f16_projection;
  lie_qwen_f16_projection_plan plan{};
  if (!norm || norm->rows != 2048 || !norm->residual || !norm->gamma ||
      !norm->scales || !up || !low || !mixed || !mixed_half ||
      (weights == nullptr) != (inject == nullptr) ||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW,
          norm->rows,10240,320,&plan)) return false;
  const auto st = static_cast<hipStream_t>(stream);
  hipLaunchKernelGGL((HcQ8NormViewMix<>),dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),
      0,st,up,static_cast<const __half*>(low),mixed,norm->rows,norm->residual,
      static_cast<__half*>(mixed_half),nullptr,norm->gamma,norm->scales);
  if (hipGetLastError()!=hipSuccess) return false;
  if (!weights) return true;
  hipLaunchKernelGGL(lie::qwen_hip::hc::HcInjectQ4NormOrdered,
      dim3(norm->rows,plan.inject_parts),dim3(plan.inject_threads),0,st,
      norm->residual,weights,inject,norm->scales,norm->gamma);
  return hipGetLastError()==hipSuccess;
}
