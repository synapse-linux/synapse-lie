// SPDX-License-Identifier: MIT
// Private host selection over the immutable R620/R621 numerical module.
#include "lie/qwen_ssm_component.h"
#include "lie/kernel_plan.h"
#include <cstdlib>
extern "C" bool lie_hip_qwen_f16_ssm_variant_retained(bool,const void *,const void *,
    const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,
    uint32_t,uint32_t,void *);
extern "C" bool lie_qualify_ssm_lds_colour(const void *,const void *,
    const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,
    uint32_t,uint32_t,void *);
extern "C" bool lie_hip_qwen_f16_ssm_variant(bool tile128,const void *w,const void *x,
    const float *cw,const float *h,float *q,float *c,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
    static const bool enabled=lie_kernel_variant_enabled(false,
        std::getenv("LIE_DIAG_SSM_LDS_COLOUR"));
    lie_qwen_f16_projection_plan p{};
    if(lie_qwen_ssm_prefill_component_plan(enabled,tile128,w,x,cw,h,q,c,n,m,k,channels,taps,&p))
        return lie_qualify_ssm_lds_colour(w,x,cw,h,q,c,n,m,k,channels,taps,stream);
    return lie_hip_qwen_f16_ssm_variant_retained(tile128,w,x,cw,h,q,c,n,m,k,channels,taps,stream);
}
