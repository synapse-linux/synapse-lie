/* SPDX-License-Identifier: MIT */
/* Semantic oracle follows the pinned DS4 routed path at
 * matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e:
 * reference/ds4_cuda.cu (F32 gate/up/SwiGLU, down and slot sum), called by
 * reference/ds4.c:41588-41594. This is an independent scalar test reference,
 * not a port of the quantized CUDA implementation. */
#include "deepseek41_moe_reference.h"
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static lie_status invalid(lie_error *error,const char *message) {
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return LIE_INVALID;
}
static int checked_product(size_t a,size_t b,size_t *out) {
    if(!out||(a&&b>SIZE_MAX/a))return 0;
    *out=a*b;return 1;
}
static int enough(const void *ptr,size_t have,size_t need) {
    return ptr&&have>=need;
}
typedef struct {
    const void *ptr;
    size_t count;
    size_t element_size;
} buffer_range;
static int ranges_disjoint(buffer_range a,buffer_range b) {
    size_t a_bytes=0,b_bytes=0;
    if(!a.ptr||!b.ptr||!checked_product(a.count,a.element_size,&a_bytes)||
       !checked_product(b.count,b.element_size,&b_bytes)||
       (uintmax_t)a_bytes>(uintmax_t)UINTPTR_MAX||
       (uintmax_t)b_bytes>(uintmax_t)UINTPTR_MAX)return 0;
    const uintptr_t a_begin=(uintptr_t)a.ptr,b_begin=(uintptr_t)b.ptr;
    const uintptr_t a_length=(uintptr_t)a_bytes,b_length=(uintptr_t)b_bytes;
    if(a_length>UINTPTR_MAX-a_begin||b_length>UINTPTR_MAX-b_begin)return 0;
    const uintptr_t a_end=a_begin+a_length,b_end=b_begin+b_length;
    return a_begin>=b_end||b_begin>=a_end;
}
static int outputs_disjoint_from_inputs(const lie_deepseek41_moe_reference_args *a,
        size_t gate_all,size_t down_all,size_t route_mid,size_t route_down) {
    const buffer_range inputs[]={
        {a->input,a->input_width,sizeof(float)},
        {a->selected,a->top_k,sizeof(int32_t)},
        {a->route_weights,a->top_k,sizeof(float)},
        {a->gate_weights,gate_all,sizeof(float)},
        {a->up_weights,gate_all,sizeof(float)},
        {a->down_weights,down_all,sizeof(float)}};
    const buffer_range outputs[]={
        {a->gate,route_mid,sizeof(float)},
        {a->up,route_mid,sizeof(float)},
        {a->mid,route_mid,sizeof(float)},
        {a->down,route_down,sizeof(float)},
        {a->output,a->output_width,sizeof(float)}};
    for(size_t i=0;i<sizeof(outputs)/sizeof(outputs[0]);++i) {
        for(size_t j=0;j<sizeof(inputs)/sizeof(inputs[0]);++j)
            if(!ranges_disjoint(outputs[i],inputs[j]))return 0;
        for(size_t j=0;j<i;++j)
            if(!ranges_disjoint(outputs[i],outputs[j]))return 0;
    }
    return 1;
}
lie_status lie_deepseek41_moe_f32_reference(
    const lie_deepseek41_moe_reference_args *a,lie_error *error) {
    if(!a||!a->input_width||!a->expert_width||!a->output_width||!a->experts||
       !a->top_k||a->top_k>a->experts||!isfinite(a->swiglu_clamp)||a->swiglu_clamp<0.f)
        return invalid(error,"Invalid DeepSeek V4.1 routed MoE reference geometry");
    size_t gate_row=0,gate_all=0,down_row=0,down_all=0,route_mid=0,route_down=0;
    if(!checked_product(a->expert_width,a->input_width,&gate_row)||
       !checked_product(a->experts,gate_row,&gate_all)||
       !checked_product(a->output_width,a->expert_width,&down_row)||
       !checked_product(a->experts,down_row,&down_all)||
       !checked_product(a->top_k,a->expert_width,&route_mid)||
       !checked_product(a->top_k,a->output_width,&route_down))
        return LIE_RESOURCE_LIMIT;
    if(!enough(a->input,a->input_count,a->input_width)||
       !enough(a->selected,a->selected_count,a->top_k)||
       !enough(a->route_weights,a->route_weight_count,a->top_k)||
       !enough(a->gate_weights,a->gate_weight_count,gate_all)||
       !enough(a->up_weights,a->up_weight_count,gate_all)||
       !enough(a->down_weights,a->down_weight_count,down_all)||
       !enough(a->gate,a->gate_count,route_mid)||
       !enough(a->up,a->up_count,route_mid)||
       !enough(a->mid,a->mid_count,route_mid)||
       !enough(a->down,a->down_count,route_down)||
       !enough(a->output,a->output_count,a->output_width))
        return invalid(error,"DeepSeek V4.1 routed MoE reference buffer is too small or missing");
    for(uint32_t slot=0;slot<a->top_k;++slot) {
        const int32_t id=a->selected[slot];
        if(id>=0&&(uint32_t)id>=a->experts)
            return invalid(error,"DeepSeek V4.1 routed expert ID is out of range");
    }
    if(!outputs_disjoint_from_inputs(a,gate_all,down_all,route_mid,route_down))
        return invalid(error,"DeepSeek V4.1 routed MoE reference buffers overlap or exceed addressable ranges");

    for(uint32_t slot=0;slot<a->top_k;++slot) {
        const int32_t selected=a->selected[slot];
        const size_t expert=selected<0?0u:(size_t)(uint32_t)selected;
        const size_t weight_base=expert*gate_row;
        const size_t routed_base=(size_t)slot*a->expert_width;
        for(uint32_t row=0;row<a->expert_width;++row) {
            const size_t row_base=weight_base+(size_t)row*a->input_width;
            float gate=0.f,up=0.f;
            for(uint32_t k=0;k<a->input_width;++k) {
                const size_t wi=row_base+k;
                gate+=a->gate_weights[wi]*a->input[k];
                up+=a->up_weights[wi]*a->input[k];
            }
            if(a->swiglu_clamp>1.0e-6f) {
                if(gate>a->swiglu_clamp)gate=a->swiglu_clamp;
                if(up>a->swiglu_clamp)up=a->swiglu_clamp;
                if(up< -a->swiglu_clamp)up= -a->swiglu_clamp;
            }
            const size_t at=routed_base+row;
            a->gate[at]=gate;
            a->up[at]=up;
            a->mid[at]=(gate/(1.f+expf(-gate)))*up*a->route_weights[slot];
        }
        const size_t down_base=expert*down_row;
        const size_t down_out=(size_t)slot*a->output_width;
        for(uint32_t row=0;row<a->output_width;++row) {
            const size_t row_base=down_base+(size_t)row*a->expert_width;
            float sum=0.f;
            for(uint32_t k=0;k<a->expert_width;++k)
                sum+=a->down_weights[row_base+k]*a->mid[routed_base+k];
            a->down[down_out+row]=sum;
        }
    }
    for(uint32_t row=0;row<a->output_width;++row) {
        float sum=0.f;
        for(uint32_t slot=0;slot<a->top_k;++slot)
            sum+=a->down[(size_t)slot*a->output_width+row];
        a->output[row]=sum;
    }
    return LIE_OK;
}
