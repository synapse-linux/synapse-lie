// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Native C ABI and complete numerical image remain in this translation unit.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-up-panel-probe.h"
#include "lie/qwen_ssm_grid.h"
namespace lie::qwen_hip::hc {
__launch_bounds__(512) __global__ void HcMixDeferredPanelKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t m,std::size_t k,const float *xn,
    __half *mixed_half,void *mixed_q8,const float *norm_scales,const float *norm_gamma) {
// Generated from the ONE canonical body: only weight base and stage stride differ.
#include "hc-up-panel-deferred-body.inc"
}
__launch_bounds__(512) __global__ void HcMixDeferredSsmPanelKernel(
    const void *__restrict__ w,const __half *__restrict__ x,
    const float *xn,__half *mixed_half,const float *norm_scales,const float *norm_gamma) {
    constexpr std::size_t batch=2048, m=10240, k=320;
#define LIE_HC_DEFERRED_SSM_PANEL 1
#include "hc-up-panel-deferred-body.inc"
#undef LIE_HC_DEFERRED_SSM_PANEL
}
}
extern "C" const void *lie_qualify_hcp_deferred_function(unsigned variant) {
    using namespace lie::qwen_hip::hc;
    if (variant==LIE_HCP_SSM_PANEL)
        return reinterpret_cast<const void *>(HcMixDeferredSsmPanelKernel);
    if (variant>LIE_HCP_RESIDENT) return nullptr;
    return variant?reinterpret_cast<const void *>(HcMixDeferredPanelKernel):
        reinterpret_cast<const void *>(HcMixDeferredNormKernel);
}
extern "C" bool lie_qualify_hcp_launch_deferred(
    const lie_hcp_binding *b,unsigned variant,void *stream) {
    const auto f=[&](unsigned i){return static_cast<float *>(b->span[i].data);};
    if (!variant) return lie_hip_qwen_hc_mix_deferred(b->span[LIE_HCP_ORIGINAL].data,
        b->span[LIE_HCP_LOW].data,f(LIE_HCP_RES),f(LIE_HCP_INJECT_W),f(LIE_HCP_MIX),
        b->span[LIE_HCP_HALF].data,f(LIE_HCP_INJECT),b->rows,2560,320,stream,
        f(LIE_HCP_SCALES),f(LIE_HCP_GAMMA));
    using namespace lie::qwen_hip::hc;
    const lie_qwen_hc_shape shape{b->rows,2560,4,0,0,0,320,false};
    lie_qwen_hc_plan plan{};
    if (!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&shape,&plan)) return false;
    const auto st=static_cast<hipStream_t>(stream);
    if (variant==LIE_HCP_SSM_PANEL) {
        hipLaunchKernelGGL(HcMixDeferredSsmPanelKernel,dim3(plan.grid_x,plan.grid_y),
            dim3(plan.threads),0,st,b->span[LIE_HCP_PACKED].data,
            static_cast<const __half *>(b->span[LIE_HCP_LOW].data),f(LIE_HCP_RES),
            static_cast<__half *>(b->span[LIE_HCP_HALF].data),
            f(LIE_HCP_SCALES),f(LIE_HCP_GAMMA));
        return hipGetLastError()==hipSuccess;
    }
    hipLaunchKernelGGL(HcMixDeferredPanelKernel,dim3(plan.grid_x,plan.grid_y),
        dim3(plan.threads),0,st,b->span[LIE_HCP_PACKED].data,
        static_cast<const __half *>(b->span[LIE_HCP_LOW].data),f(LIE_HCP_MIX),
        b->rows,10240,320,f(LIE_HCP_RES),static_cast<__half *>(b->span[LIE_HCP_HALF].data),
        nullptr,f(LIE_HCP_SCALES),f(LIE_HCP_GAMMA));
    if (hipGetLastError()!=hipSuccess) return false;
    if (b->inject) {
        hipLaunchKernelGGL((HcInjectDeferredNormKernel<float,false>),
            dim3(plan.inject_grid_x,plan.inject_grid_y),dim3(plan.inject_threads),
            0,st,f(LIE_HCP_RES),nullptr,f(LIE_HCP_INJECT_W),nullptr,f(LIE_HCP_INJECT),
            2560,f(LIE_HCP_SCALES),f(LIE_HCP_GAMMA));
    }
    return hipGetLastError()==hipSuccess;
}

#if defined(LIE_QWEN_HC_Q4_RESIDUAL_ENABLED) && LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
#include "hc_q4_residual.hpp"
#endif
