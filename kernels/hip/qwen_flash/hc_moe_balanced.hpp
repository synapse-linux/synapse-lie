// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_HC_MOE_BALANCED_HPP
#define LIE_HIP_QWEN_HC_MOE_BALANCED_HPP
// R567-qualified value ownership over the same shared numerical body.
// The C17 model owner retains target, phase, context, shape and span admission.
#include "hc_moe_issue_fence.hpp"
#include "hc_moe_balanced_map.h"
namespace lie::qwen_hip::hc {
__global__ void HcMoeBalancedPrepareKernel(
    float* res,const __half* expert_out,const float* weights,
    const float* shared_out,const float* gate,std::uint32_t gate_stride,
    std::uint32_t used,const float* inject,std::uint32_t inject_parts,
    const float* gamma,float* norm_scales,std::uint32_t hidden,float eps,
    __half* norm_half,const float* next_inject_w,float* next_inject) {
#define LIE_HC_MOE_NEXT_INJECT 1
#define LIE_HC_MOE_REGISTER_EVEN_PRIVATE 1
#define LIE_HC_MOE_STAGE_MARK(index) HcMoeIssueFence()
#define LIE_HC_MOE_BALANCED_PREPARE 1
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_BALANCED_PREPARE
#undef LIE_HC_MOE_STAGE_MARK
#undef LIE_HC_MOE_REGISTER_EVEN_PRIVATE
#undef LIE_HC_MOE_NEXT_INJECT
}
}
#endif
