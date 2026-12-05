// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_HC_MOE_ISSUE_FENCE_HPP
#define LIE_HIP_QWEN_HC_MOE_ISSUE_FENCE_HPP
// Private clock-free control for the R499 instrumentation observation.
// Original arithmetic/barriers/ABI remain; this is not a model selector.
#include "hc_moe_register_even.hpp"
#if defined(LIE_QWEN_HC_Q4_RESIDUAL_ENABLED) && LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
#include "hc_q4_residual_math.hpp"
#endif
namespace lie::qwen_hip::hc {
__device__ __forceinline__ void HcMoeIssueFence(){
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("" ::: "memory");
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}
__global__ void HcMoeHalfIssueFenceKernel(
    float* res,const __half* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,
    std::uint32_t used,const float* inject,std::uint32_t inject_parts,
    const float* gamma,float* norm_scales,std::uint32_t hidden,float eps,
    __half* norm_half,const float* next_inject_w,float* next_inject){
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_MOE_STAGE_MARK(index) HcMoeIssueFence()
  static_assert(kThreads==256);
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_STAGE_MARK
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}

#if defined(LIE_QWEN_HC_Q4_RESIDUAL_ENABLED) && LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
__global__ void HcMoeHalfResidualResume(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, float* norm_scales, std::uint32_t hidden, float eps,
    __half* norm_half, const float* next_inject_w, float* next_inject,
    const float* prior_out, const float* prior_weights) {
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_MOE_STAGE_MARK(index) HcMoeIssueFence()
    static_assert(kThreads == 256);
#define LIE_HC_MOE_RESIDUAL_RESUME 1
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_RESIDUAL_RESUME
#undef LIE_HC_MOE_STAGE_MARK
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}

#endif
}
#endif
