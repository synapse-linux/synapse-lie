/* SPDX-License-Identifier: MIT */
/* Shape and loan policy for the pinned TensorFold qmm_prefill8w numerical body. */
#include "lie/cuda_modelopt_prefill8w.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(lie_cuda_span a,uint64_t bytes,uint32_t align) {
    uintptr_t p=(uintptr_t)a.data;
    return p && !(p%align) && bytes<=a.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
lie_status lie_cuda_modelopt_quantize8_plan(const lie_cuda_modelopt_quantize8_args *a,
    lie_cuda_modelopt_quantize8_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->m || a->m>INT_MAX || !a->k || a->k>INT_MAX || a->k%64 ||
       a->input_stride<a->k || a->input_stride>INT_MAX)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 row quantization geometry");
    const uint64_t input=((uint64_t)(a->m-1)*a->input_stride+a->k)*2;
    const uint64_t x8=(uint64_t)a->m*a->k;
    const uint64_t scale=(uint64_t)a->m*4;
    if(input>SIZE_MAX || x8>SIZE_MAX || scale>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 row quantization exceeds address space");
    *out=(lie_cuda_modelopt_quantize8_sizes){input,x8,scale};return LIE_OK;
}
lie_status lie_cuda_modelopt_quantize8_validate(const lie_cuda_modelopt_quantize8_args *a,
    lie_cuda_modelopt_quantize8_sizes *out,lie_error *e) {
    lie_cuda_modelopt_quantize8_sizes z;
    lie_status s=lie_cuda_modelopt_quantize8_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->input,z.input_bytes,2) ||
       !span(a->x8,z.x8_bytes,16) || !span(a->row_scale,z.row_scale_bytes,4) ||
       overlap(a->input,z.input_bytes,a->x8,z.x8_bytes) ||
       overlap(a->input,z.input_bytes,a->row_scale,z.row_scale_bytes) ||
       overlap(a->x8,z.x8_bytes,a->row_scale,z.row_scale_bytes))
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 row quantization GPU spans");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_modelopt_fp8_groups_plan(const lie_cuda_modelopt_fp8_groups_args *a,
    lie_cuda_modelopt_fp8_groups_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       (a->mode!=LIE_MODELOPT_FP8_GROUP_MX &&
        a->mode!=LIE_MODELOPT_FP8_GROUP_BLOCK) ||
       !a->npad || a->npad>INT_MAX || a->npad%128 ||
       !a->k || a->k>INT_MAX || a->k%64)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 scale-group geometry");
    const uint64_t cells=(uint64_t)a->npad*a->k;
    const uint64_t source=a->mode==LIE_MODELOPT_FP8_GROUP_MX?cells/32:cells/64*4;
    const uint64_t group=a->mode==LIE_MODELOPT_FP8_GROUP_MX?cells/32*2:cells/64*2;
    if(source>SIZE_MAX || group>SIZE_MAX || group/2>UINT32_MAX*256ull)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 scale-group output exceeds address space");
    *out=(lie_cuda_modelopt_fp8_groups_sizes){source,group};return LIE_OK;
}
lie_status lie_cuda_modelopt_fp8_groups_validate(const lie_cuda_modelopt_fp8_groups_args *a,
    lie_cuda_modelopt_fp8_groups_sizes *out,lie_error *e) {
    lie_cuda_modelopt_fp8_groups_sizes z;
    lie_status s=lie_cuda_modelopt_fp8_groups_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->source,z.source_bytes,a->mode==LIE_MODELOPT_FP8_GROUP_MX?1:4) ||
       !span(a->groups,z.group_bytes,2) || overlap(a->source,z.source_bytes,a->groups,z.group_bytes))
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 scale-group GPU spans");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_q8_0_stage_fp8_plan(const lie_cuda_q8_0_stage_fp8_args *a,
    lie_cuda_q8_0_stage_fp8_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->n || a->n>INT_MAX || !a->npad || a->npad<a->n ||
       a->npad>INT_MAX || a->npad%128 || !a->k || a->k>INT_MAX || a->k%64)
        return fail(e,LIE_INVALID,"Invalid Q8_0 to FP8 staging geometry");
    const uint64_t input=(uint64_t)a->n*(a->k/32u)*34u;
    const uint64_t output=(uint64_t)a->npad*a->k;
    const uint64_t scales=(uint64_t)a->npad*(a->k/64u)*2u;
    if(input>SIZE_MAX || output>SIZE_MAX || scales>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Q8_0 to FP8 staging exceeds address space");
    *out=(lie_cuda_q8_0_stage_fp8_sizes){input,output,scales};return LIE_OK;
}
lie_status lie_cuda_q8_0_stage_fp8_validate(const lie_cuda_q8_0_stage_fp8_args *a,
    lie_cuda_q8_0_stage_fp8_sizes *out,lie_error *e) {
    lie_cuda_q8_0_stage_fp8_sizes z;
    lie_status s=lie_cuda_q8_0_stage_fp8_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->q8_0,z.q8_0_bytes,2) ||
       !span(a->fp8,z.fp8_bytes,16) || !span(a->group_scale,z.group_scale_bytes,16) ||
       overlap(a->q8_0,z.q8_0_bytes,a->fp8,z.fp8_bytes) ||
       overlap(a->q8_0,z.q8_0_bytes,a->group_scale,z.group_scale_bytes) ||
       overlap(a->fp8,z.fp8_bytes,a->group_scale,z.group_scale_bytes))
        return fail(e,LIE_INVALID,"Invalid Q8_0 to FP8 staging GPU spans");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill8w_plan(const lie_cuda_modelopt_prefill8w_args *a,
    lie_cuda_modelopt_prefill8w_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->m || a->m>INT_MAX || !a->n || a->n>INT_MAX-127 ||
       !a->k || a->k>INT_MAX || a->k%64 ||
       a->npad<a->n || a->npad>INT_MAX || a->npad%128 ||
       (a->group!=32 && a->group!=64) || a->tile>2 || a->l64>1 || a->f32>1 ||
       (a->l64 && a->group!=32))
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 prompt GEMM geometry");
    const uint32_t bm=a->tile==1?64:128;
    const uint32_t wm=a->tile==1?1:2;
    const uint32_t wn=a->tile==2?4:a->tile==1?4:2;
    const uint32_t stages=a->tile==1?4:3;
    const uint64_t x=(uint64_t)a->m*a->k;
    const uint64_t row=(uint64_t)a->m*4;
    const uint64_t w=(uint64_t)a->npad*a->k;
    const uint64_t groups=(uint64_t)(a->k/a->group)*a->npad*2;
    const uint64_t output=(uint64_t)a->m*a->n*(a->f32?4:2);
    const uint64_t grid=(((uint64_t)a->m+bm-1)/bm)*(((uint64_t)a->n+127)/128);
    const uint32_t stage=bm*a->group+128*a->group+128*2;
    const uint32_t smem=stages*stage;
    if(x>SIZE_MAX || row>SIZE_MAX || w>SIZE_MAX || groups>SIZE_MAX ||
       output>SIZE_MAX || grid>INT_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 prompt GEMM exceeds address space or grid");
    *out=(lie_cuda_modelopt_prefill8w_sizes){x,row,w,groups,output,
        (uint32_t)grid,wm*wn*32,smem};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill8w_validate(const lie_cuda_modelopt_prefill8w_args *a,
    lie_cuda_modelopt_prefill8w_sizes *out,lie_error *e) {
    lie_cuda_modelopt_prefill8w_sizes z;
    lie_status s=lie_cuda_modelopt_prefill8w_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->x8,z.x8_bytes,16) ||
       !span(a->row_scale,z.row_scale_bytes,4) ||
       !span(a->weight,z.weight_bytes,16) ||
       !span(a->group_scale,z.group_scale_bytes,16) ||
       !span(a->output,z.output_bytes,a->f32?4:2))
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 prompt GEMM GPU spans");
    const lie_cuda_span src[]={a->x8,a->row_scale,a->weight,a->group_scale};
    const uint64_t bytes[]={z.x8_bytes,z.row_scale_bytes,z.weight_bytes,z.group_scale_bytes};
    for(unsigned i=0;i<4;++i) {
        if(overlap(src[i],bytes[i],a->output,z.output_bytes))
            return fail(e,LIE_INVALID,"ModelOpt FP8 prompt GEMM output overlaps input");
        for(unsigned j=0;j<i;++j)if(overlap(src[i],bytes[i],src[j],bytes[j]))
            return fail(e,LIE_INVALID,"ModelOpt FP8 prompt GEMM inputs overlap");
    }
    *out=z;return LIE_OK;
}
