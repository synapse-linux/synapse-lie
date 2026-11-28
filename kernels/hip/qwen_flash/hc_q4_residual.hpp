// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared producer and MoE bodies with the two-step F32 residual update.
#pragma once
#include "lie/qwen_hc_q4_residual.h"
#include "hc_down_input_panel.hpp"
#include "hc_moe_register_even_map.h"
#include "hc_q4_residual_math.hpp"
#include <cstdlib>

namespace lie::qwen_hip::hc {
__global__ void HcQ4ResidualProducer(float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, float* xn, __half* norm_half,
    std::uint32_t hidden, float eps, const float* next_w, float* next_inject,
    float* norm_scales, float* residual_weights) {
  constexpr bool kWaveScale = true, kMaterialize = false;
#define LIE_HC_NEXT_INJECT 1
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_HC_Q8_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_Q4_DEFER_RESIDUAL 1
#include "hc_combine_f32_half.inc"
#undef LIE_HC_Q4_DEFER_RESIDUAL
#undef LIE_HC_Q8_REGISTER_EVEN_PRIVATE
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_HC_NEXT_INJECT
}

template<int Mode>
__global__ void HcResidualInputReuse(float* res, const float* block_out, const float* inject,
    std::uint32_t runtime_parts, const float* gamma, float* xn, __half* norm_half,
    std::uint32_t runtime_hidden, float eps, const float* next_w, float* next_inject,
    float* norm_scales, float* residual_weights) {
  static_assert(Mode == 1);
  const auto hidden = runtime_hidden;
  const auto inject_parts = runtime_parts;
  constexpr bool kWaveScale = true, kMaterialize = false;
#define LIE_HC_NEXT_INJECT 1
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_HC_Q8_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_Q4_DEFER_RESIDUAL 1
#define LIE_HC_Q4_PANEL32 1
#include "hc_combine_f32_half.inc"
#undef LIE_HC_Q4_PANEL32
#undef LIE_HC_Q4_DEFER_RESIDUAL
#undef LIE_HC_Q8_REGISTER_EVEN_PRIVATE
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_HC_NEXT_INJECT
}

__global__ void HcQ4ResidualMoeKernel(float* res, const float* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, float* xn, std::uint32_t hidden, float eps, __half* norm_half,
    const float* prior_out, const float* prior_weight) {
#define LIE_HC_Q4_DEFER_RESIDUAL 1
#include "hc_moe_f32_half.inc"
#undef LIE_HC_Q4_DEFER_RESIDUAL
}

__global__ void HcQ4ResidualDeferredNorm(float* res, const float* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, std::uint32_t hidden, float eps, __half* norm_half,
    const float* prior_out, const float* prior_weight, float* norm_scales) {
#define LIE_HC_Q4_DEFER_RESIDUAL 1
#define LIE_HC_Q4_DEFER_NORM 1
#include "hc_moe_f32_half.inc"
#undef LIE_HC_Q4_DEFER_NORM
#undef LIE_HC_Q4_DEFER_RESIDUAL
}

__global__ void FusedQ4MoeNextInject(float* res,const float* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,std::uint32_t used,
    const float* inject,std::uint32_t inject_parts,const float* gamma,std::uint32_t hidden,
    float eps,__half* norm_half,const float* prior_out,const float* prior_weight,float* norm_scales,
    const float* next_w,float* next_inject) {
#define LIE_HC_Q4_DEFER_RESIDUAL 1
#define LIE_HC_Q4_DEFER_NORM 1
#define LIE_HC_Q4_FUSE_NEXT_INJECT 1
#include "hc_moe_f32_half.inc"
#undef LIE_HC_Q4_FUSE_NEXT_INJECT
#undef LIE_HC_Q4_DEFER_NORM
#undef LIE_HC_Q4_DEFER_RESIDUAL
}
__device__ __forceinline__ void Accumulate4(float4& out, float w, const float4& x) {
    out.x = __fmaf_rn(w, x.x, out.x);
    out.y = __fmaf_rn(w, x.y, out.y);
    out.z = __fmaf_rn(w, x.z, out.z);
    out.w = __fmaf_rn(w, x.w, out.w);
}

__global__ void Q4DimensionOwnerNextInject(float* res,const float* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,std::uint32_t used,
    const float* inject,std::uint32_t inject_parts,const float* gamma,std::uint32_t hidden,
    float eps,__half* norm_half,const float* prior_out,const float* prior_weight,float* norm_scales,
    const float* next_w,float* next_inject) {
  constexpr bool kStreamExpertLoads = false;
#include "hc_q4_register_epilogue.inc"
}

__global__ void Q4StreamingExpertNextInject(float* res,const float* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,std::uint32_t used,
    const float* inject,std::uint32_t inject_parts,const float* gamma,std::uint32_t hidden,
    float eps,__half* norm_half,const float* prior_out,const float* prior_weight,float* norm_scales,
    const float* next_w,float* next_inject) {
  constexpr bool kStreamExpertLoads = true;
#include "hc_q4_register_epilogue.inc"
}

}

extern "C" bool lie_hip_qwen_hc_q4_residual_produce(const lie_qwen_hqv_binding* b,
    const lie_qwen_hc_q4_residual* state,float eps,void* stream) {
  const bool valid = b && b->rows == LIE_QWEN_Q4_TERMINAL_ROWS
      ? lie_qwen_hc_q4_terminal_view_valid(b, state)
      : lie_qwen_hc_q4_residual_view_valid(b, state);
  if (!valid || state->pending ||
      !__builtin_isfinite(eps) || eps<=0) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  const auto kernel = state->panel32_input ? lie::qwen_hip::hc::HcResidualInputReuse<1>
                                            : lie::qwen_hip::hc::HcQ4ResidualProducer;
  hipLaunchKernelGGL(kernel,dim3(b->rows),dim3(256),0,
      static_cast<hipStream_t>(stream),f(LIE_QWEN_HQV_RES),f(LIE_QWEN_HQV_BLOCK),
      f(LIE_QWEN_HQV_INJECT),3,f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_NORMAL),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_NORM_HALF].data),2560,eps,
      f(LIE_QWEN_HQV_NEXT_W),f(LIE_QWEN_HQV_NEXT),f(LIE_QWEN_HQV_SCALES),
      static_cast<float*>(state->weights.data));
  return hipGetLastError()==hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_q4_residual_resume(float* res,const float* prior_out,
    const lie_qwen_hc_q4_residual* state,const float* expert,const float* expert_weight,
    const float* shared,const float* gate,float* inject,const float* gamma,
    float* normal,float* norm_scales,void* norm_half,float eps,const float* next_w,void* stream) {
  if (!res||!prior_out||!state||!state->pending||!state->weights.data||!expert||
      !expert_weight||!shared||!gate||!inject||!gamma||!norm_half||
      (normal==nullptr)==(norm_scales==nullptr)||
      (next_w&&!norm_scales)||
      !__builtin_isfinite(eps)||eps<=0) return false;
  const auto st=static_cast<hipStream_t>(stream);
  const auto half=static_cast<__half*>(norm_half);
  const auto prior_weight=static_cast<const float*>(state->weights.data);
  if (next_w) {
    // The Q4 prefill binding retires the current injection partials before
    // publishing the next ones into the same allocation.
    static const bool dimension_owner = lie_kernel_variant_enabled(true,
        std::getenv("LIE_DIAG_Q4_HC_DIMENSION_OWNER"));
    static const bool stream_experts = lie_kernel_variant_enabled(false,
        std::getenv("LIE_DIAG_Q4_HC_STREAM_EXPERT"));
    // The exact first-chunk FFN publishes the matching 16-byte-aligned rows.
    const bool use_streamed = stream_experts && state->packed_mix_only &&
                             reinterpret_cast<uintptr_t>(expert) % 16 == 0;
    const auto ordered = use_streamed ? lie::qwen_hip::hc::Q4StreamingExpertNextInject
                                      : lie::qwen_hip::hc::Q4DimensionOwnerNextInject;
    const auto kernel = dimension_owner ? ordered : lie::qwen_hip::hc::FusedQ4MoeNextInject;
    hipLaunchKernelGGL(kernel,dim3(2048),dim3(256),0,
        st,res,expert,expert_weight,shared,gate,513,10,inject,3,gamma,2560,eps,
        half,prior_out,prior_weight,norm_scales,next_w,inject);
  } else if (norm_scales) {
    hipLaunchKernelGGL(lie::qwen_hip::hc::HcQ4ResidualDeferredNorm,dim3(2048),dim3(256),0,
        st,res,expert,expert_weight,shared,gate,513,10,inject,3,gamma,2560,eps,
        half,prior_out,prior_weight,norm_scales);
  } else {
    hipLaunchKernelGGL(lie::qwen_hip::hc::HcQ4ResidualMoeKernel,dim3(2048),dim3(256),0,
        st,res,expert,expert_weight,shared,gate,513,10,inject,3,gamma,normal,2560,
        eps,half,prior_out,prior_weight);
  }
  return hipGetLastError()==hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_q4_retire_last(
    float* res, const float* prior, const lie_qwen_hc_q4_residual* state,
    const float* expert, const float* weight, const float* shared, const float* gate,
    const float* inject, void* stream) {
  if (!res || !prior || !state || !state->pending || !state->weights.data ||
      state->weights.bytes != 2048 * 4 * sizeof(float) ||
      !expert || !weight || !shared || !gate || !inject) {
    return false;
  }
  // The resident kernel owns one independent token. Bind row 2047 as row 0.
  // Its second output (the next norm) is unused by the terminal logits head.
  constexpr std::size_t row = 2047, hidden = 2560, branches = 4, used = 10;
  constexpr std::size_t gate_stride = 513, inject_parts = 3;
  hipLaunchKernelGGL(lie::qwen_hip::hc::HcQ4ResidualMoeKernel, dim3(1), dim3(256), 0,
      static_cast<hipStream_t>(stream), res + row * branches * hidden,
      expert + row * used * hidden, weight + row * used, shared + row * hidden,
      gate + row * gate_stride, gate_stride, used, inject + row * branches * inject_parts,
      inject_parts, nullptr, nullptr, hidden, 0.0f, nullptr, prior + row * hidden,
      static_cast<const float*>(state->weights.data) + row * branches);
  return hipGetLastError() == hipSuccess;
}
