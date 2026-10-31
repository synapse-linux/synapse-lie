/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ssm_component.h"
#include "lie/qwen_ssm_q8_address.h"

bool lie_qwen_ssm_prefill_component_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!qualified || tile128 || !out || sizeof(uintptr_t)!=8 || rows!=2048 ||
        m!=16384 || k!=2560 || channels!=10240 || taps!=4 ||
        !lie_qwen_f16_ssm_variant_plan_make(false,rows,m,k,&p) ||
        !lie_qwen_f16_ssm_buffer_select(&p,rows,weights,true) ||
        !lie_ssm_q8_io_aligned(input,coefficients,history,qkv,convolved))return false;
    const void *ptrs[]={weights,input,coefficients,history,qkv,convolved};
    const size_t bytes[]={LIE_SSM_Q8_BYTES,(size_t)rows*k*2,
        (size_t)channels*taps*4,(size_t)channels*3*4,
        (size_t)rows*m*4,(size_t)rows*channels*4};
    for(unsigned i=0;i<6;i++) {
        const uintptr_t a=(uintptr_t)ptrs[i];
        if(!a || bytes[i]>UINTPTR_MAX-a)return false;
        for(unsigned j=0;j<i;j++) {
            const uintptr_t b=(uintptr_t)ptrs[j];
            if(a<b+bytes[j] && b<a+bytes[i])return false;
        }
    }
    *out=p;return true;
}

bool lie_qwen_ssm_lds_layout_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!out || !lie_qwen_ssm_prefill_component_plan(qualified,tile128,weights,
            input,coefficients,history,qkv,convolved,rows,m,k,channels,taps,&p))
        return false;
    p.route=LIE_QWEN_F16_CONV_LDS_COLOUR;
    *out=p;return true;
}

bool lie_qwen_ssm_grid4_fixed_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!out || !lie_qwen_ssm_prefill_component_plan(qualified,tile128,weights,
            input,coefficients,history,qkv,convolved,rows,m,k,channels,taps,&p))
        return false;
    p.route=LIE_QWEN_F16_CONV_GRID4_FIXED;
    *out=p;return true;
}
