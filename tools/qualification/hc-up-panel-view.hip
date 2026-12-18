// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Rebuild the selected complete projection image, including its fixed caller.
#include "../../kernels/hip/qwen_flash/attention_fixed_surface.hip"
#include "hc-up-panel-probe.h"
namespace lie::qwen_hip::f16_projection {
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcQ8NormViewPanelMix(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,const float *xn,__half *mixed_half,void *mixed_q8,
    const float *norm_gamma,const float *norm_scales) {
    static_assert(BM==256 && BN==128 && BK==1 && WM==4 && WN==2 &&
        kRowGroup==8 && kHcMix && !kSsmConv && !kAttention && kHalfWeights &&
        kHcUpChains && !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
    constexpr std::size_t runtime_m=10240,runtime_k=320;
    const float *conv_w=nullptr;float *conv_out=nullptr;
    AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_HC_Q8_NORM_VIEW 1
#include "hc-up-panel-view-body.inc"
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_QWEN_SSM_PLANAR
}
}
extern "C" const void *lie_qualify_hcp_view_function(unsigned variant) {
    using namespace lie::qwen_hip::f16_projection;
    if (variant>1) return nullptr;
    return variant?reinterpret_cast<const void *>(HcQ8NormViewPanelMix<>):
        reinterpret_cast<const void *>(HcQ8NormViewMix<>);
}
extern "C" bool lie_qualify_hcp_launch_view(
    const lie_hcp_binding *b,unsigned variant,void *stream) {
    using namespace lie::qwen_hip::f16_projection;
    lie_qwen_f16_projection_plan p{};
    if (!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,
        b->rows,10240,320,&p)) return false;
    const auto f=[&](unsigned i){return static_cast<float *>(b->span[i].data);};
    const auto st=static_cast<hipStream_t>(stream);
    if (variant) {
        hipLaunchKernelGGL((HcQ8NormViewPanelMix<>),dim3(p.grid_x,p.grid_y),dim3(p.threads),
            0,st,b->span[LIE_HCP_PACKED].data,static_cast<const __half *>(b->span[LIE_HCP_LOW].data),
            f(LIE_HCP_MIX),b->rows,f(LIE_HCP_RES),static_cast<__half *>(b->span[LIE_HCP_HALF].data),
            b->span[LIE_HCP_Q8].data,f(LIE_HCP_GAMMA),f(LIE_HCP_SCALES));
    } else {
        hipLaunchKernelGGL((HcQ8NormViewMix<>),dim3(p.grid_x,p.grid_y),dim3(p.threads),
            0,st,b->span[LIE_HCP_ORIGINAL].data,static_cast<const __half *>(b->span[LIE_HCP_LOW].data),
            f(LIE_HCP_MIX),b->rows,f(LIE_HCP_RES),static_cast<__half *>(b->span[LIE_HCP_HALF].data),
            b->span[LIE_HCP_Q8].data,f(LIE_HCP_GAMMA),f(LIE_HCP_SCALES));
    }
    return hipGetLastError()==hipSuccess;
}
extern "C" const void *lie_qualify_hcp_deferred_function(unsigned);
extern "C" const void *lie_qualify_hcp_function(unsigned kind,unsigned variant) {
    if (kind>LIE_HCP_VIEW || (kind==LIE_HCP_VIEW && variant>LIE_HCP_RESIDENT)) return nullptr;
    return kind==LIE_HCP_DEFERRED?lie_qualify_hcp_deferred_function(variant):
        lie_qualify_hcp_view_function(variant);
}

#if defined(LIE_QWEN_HC_Q4_RESIDUAL_ENABLED) && LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
#include "hc_q4_residual_panel.hpp"
#endif
