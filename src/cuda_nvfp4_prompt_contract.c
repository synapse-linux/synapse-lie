/* SPDX-License-Identifier: MIT */
/* Shape and tile policy from pinned TensorFold cuda/nvfp4/prompt.cpp/.cu. */
#include "lie/cuda_nvfp4_prompt.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<an:x-y<bn;
}
lie_status lie_cuda_nvfp4_prompt_plan(const lie_cuda_nvfp4_prompt_args *a,lie_cuda_nvfp4_prompt_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       a->mode>LIE_CUDA_PROMPT_MXFP8 || a->tile>5 ||
       !a->m || a->m>INT32_MAX || !a->n || a->n>INT32_MAX-127 ||
       !a->k || a->k>INT32_MAX || a->k%64 ||
       a->npad>INT32_MAX || a->npad<a->n || a->npad%128 ||
       a->x_stride<a->k || a->x_stride>INT32_MAX ||
       (a->m>1 && a->x_stride%8) || a->f32>1)
        return fail(e,LIE_INVALID,"Invalid NVFP4 prompt geometry or tile");
    const uint32_t bm=a->tile==3 || a->tile==5?64:128;
    const uint32_t bn=a->tile==1?256:128;
    uint64_t x=((uint64_t)(a->m-1)*a->x_stride+a->k)*2;
    uint64_t w=(uint64_t)a->npad*a->k/(a->mode==LIE_CUDA_PROMPT_FP4?2:1);
    uint64_t scales=a->mode==LIE_CUDA_PROMPT_FP4?(uint64_t)a->npad*a->k/16:
        a->mode==LIE_CUDA_PROMPT_MXFP8?(uint64_t)a->npad*a->k/32:0;
    uint64_t output=(uint64_t)a->m*a->n*(a->f32?4:2);
    uint64_t grid=(((uint64_t)a->m+bm-1)/bm)*(((uint64_t)a->n+bn-1)/bn);
    if(x>SIZE_MAX || w>SIZE_MAX || scales>SIZE_MAX || output>SIZE_MAX || grid>INT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"NVFP4 prompt exceeds address space or CUDA grid");
    *out=(lie_cuda_nvfp4_prompt_sizes){x,w,scales,output,bm,bn};return LIE_OK;
}
lie_status lie_cuda_nvfp4_prompt_validate(const lie_cuda_nvfp4_prompt_args *a,lie_cuda_nvfp4_prompt_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_prompt_sizes z;
    lie_status s=lie_cuda_nvfp4_prompt_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->x,z.x_bytes,16) || !span(a->weight,z.weight_bytes,16) ||
       (z.scale_bytes && !span(a->block_scale,z.scale_bytes,16)) ||
       !span(a->output,z.output_bytes,a->f32?4:2))
        return fail(e,LIE_INVALID,"Invalid NVFP4 prompt spans or stream");
    const lie_cuda_span src[]={a->x,a->weight,a->block_scale};
    const uint64_t bytes[]={z.x_bytes,z.weight_bytes,z.scale_bytes};
    for(unsigned i=0;i<3;++i)if(bytes[i] && overlap(src[i],bytes[i],a->output,z.output_bytes))
        return fail(e,LIE_INVALID,"NVFP4 prompt output overlaps source");
    *out=z;return LIE_OK;
}
