/* SPDX-License-Identifier: MIT */
/* C17 composition of pinned forward.py::_readout_b16. */
#include "lie/cuda_modelopt_hc.h"
#include "cuda_hc_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
static void mm_args(const lie_cuda_modelopt_hc_args *a,
                    lie_cuda_qwen_bf16_mm_args *down,lie_cuda_qwen_bf16_mm_args *up) {
    const uint32_t wide=a->dims*a->streams;
    const uint32_t narrow=a->low+a->has_inject*a->streams;
    *down=(lie_cuda_qwen_bf16_mm_args){.abi_version=1,.struct_bytes=sizeof(*down),
        .m=a->rows,.n=narrow,.k=wide,.input_stride=wide,.output_f32=1,
        .stream=a->stream,.x=a->normed,.weights=a->down_weight,
        .output=a->down,.partials=a->down_partials};
    *up=(lie_cuda_qwen_bf16_mm_args){.abi_version=1,.struct_bytes=sizeof(*up),
        .m=a->rows,.n=wide,.k=a->low,.input_stride=a->low,
        .stream=a->stream,.x=a->act,.weights=a->up_weight,
        .output=a->up,.partials=a->up_partials};
}
static lie_cuda_hc_args glue_args(const lie_cuda_modelopt_hc_args *a) {
    lie_cuda_hc_args h={.abi_version=1,.struct_bytes=sizeof(h),
        .rows=a->rows,.dims=a->dims,.streams=a->streams,.low=a->low,
        .has_inject=a->has_inject,.epsilon=a->epsilon,.stream=a->stream};
    h.buffers[LIE_HC_H]=a->h;h.buffers[LIE_HC_PSS]=a->pss;
    h.buffers[LIE_HC_SCALE]=a->scale;h.buffers[LIE_HC_NORMED]=a->normed;
    h.buffers[LIE_HC_NORM_SUMS]=a->norm_sums;h.buffers[LIE_HC_DOWN]=a->down;
    h.buffers[LIE_HC_ACT]=a->act;h.buffers[LIE_HC_ACT_SUMS]=a->act_sums;
    h.buffers[LIE_HC_INJECT]=a->inject;h.buffers[LIE_HC_UP]=a->up;
    h.buffers[LIE_HC_MIXED]=a->mixed;h.buffers[LIE_HC_MIX_SUMS]=a->mix_sums;
    return h;
}
lie_status lie_cuda_modelopt_hc_plan(const lie_cuda_modelopt_hc_args *a,
                                      lie_cuda_modelopt_hc_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || a->rows>65535 || !a->dims || a->dims>65536 || a->dims%512 ||
       !a->streams || a->streams>8 || (a->streams&(a->streams-1)) ||
       !a->low || a->low>4096 || a->low%32 || a->has_inject>1 ||
       !isfinite(a->epsilon) || a->epsilon<=0 ||
       (uint64_t)a->dims*a->streams>UINT32_MAX)
        return bad(e,"Invalid ModelOpt BF16 hyper-connection geometry");
    lie_cuda_qwen_bf16_mm_args down,up;
    mm_args(a,&down,&up);
    lie_status s=lie_cuda_qwen_bf16_mm_plan(&down,&out->down,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen_bf16_mm_plan(&up,&out->up,e);
}
lie_status lie_cuda_modelopt_hc_validate(const lie_cuda_modelopt_hc_args *a,
                                          lie_cuda_modelopt_hc_sizes *out,lie_error *e) {
    lie_cuda_modelopt_hc_sizes z;
    lie_status s=lie_cuda_modelopt_hc_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream)return bad(e,"Missing ModelOpt BF16 hyper-connection stream or plan");
    lie_cuda_qwen_bf16_mm_args down,up;
    mm_args(a,&down,&up);
    s=lie_cuda_qwen_bf16_mm_validate(&down,&z.down,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_bf16_mm_validate(&up,&z.up,e);if(s!=LIE_OK)return s;
    const uint64_t rows=a->rows,dims=a->dims,streams=a->streams,wide=dims*streams;
    const uint64_t bytes[]={rows*wide*2,rows*(dims/256)*streams*4,wide*4,
        rows*wide*2,rows*(wide/32)*4,z.down.output_bytes,
        rows*a->low*2,rows*(a->low/32)*4,a->has_inject?rows*streams*2:0,
        z.up.output_bytes,rows*dims*2,rows*(dims/32)*4,
        z.down.weight_bytes,z.up.weight_bytes,z.down.partial_bytes,z.up.partial_bytes};
    const lie_cuda_span items[]={a->h,a->pss,a->scale,a->normed,a->norm_sums,
        a->down,a->act,a->act_sums,a->inject,a->up,a->mixed,a->mix_sums,
        a->down_weight,a->up_weight,a->down_partials,a->up_partials};
    const uint32_t align[]={16,4,4,16,4,4,16,4,2,16,16,4,2,2,4,4};
    for(unsigned i=0;i<16;++i) {
        if(!bytes[i]) {
            if(items[i].data || items[i].bytes)return bad(e,"Unused ModelOpt BF16 HC span must be empty");
            continue;
        }
        if(!span(items[i],bytes[i],align[i]))return bad(e,"Invalid ModelOpt BF16 HC buffer capacity");
        for(unsigned j=0;j<i;++j)
            if(overlap(items[i],bytes[i],items[j],bytes[j]))
                return bad(e,"ModelOpt BF16 HC buffers overlap");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_modelopt_hc_enqueue(const lie_cuda_modelopt_hc_args *a,lie_error *e) {
    lie_cuda_modelopt_hc_sizes z;
    lie_status s=lie_cuda_modelopt_hc_validate(a,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_args glue=glue_args(a);
    lie_cuda_qwen_bf16_mm_args down,up;mm_args(a,&down,&up);
    s=lie_cuda_hc_norm(&glue,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_bf16_mm_enqueue(&down,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_act_f32(&glue,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_bf16_mm_enqueue(&up,e);if(s!=LIE_OK)return s;
    return lie_cuda_hc_mix(&glue,e);
}
