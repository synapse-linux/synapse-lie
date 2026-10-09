/* SPDX-License-Identifier: MIT */
/* Shape policy follows pinned TensorFold qwen4_exp/cuda/qmm.py::split_k/bucket
 * and cuda/nvfp4/qmmf.cu. No payload reads or GPU work. */
#include "lie/cuda_nvfp4_qmmf.h"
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
lie_status lie_cuda_nvfp4_qmmf_plan(const lie_cuda_nvfp4_qmmf_args *a,lie_cuda_nvfp4_qmmf_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       a->mode>LIE_CUDA_QMMF_FP8G || !a->m || a->m>INT32_MAX ||
       !a->n || a->n>INT32_MAX-127 || !a->k || a->k>INT32_MAX || a->k%64 ||
       !a->npad ||
       a->x_stride<a->k || a->x_stride>INT32_MAX || a->x_stride%8 ||
       a->compute_major<8 || a->f32>1)
        return fail(e,LIE_INVALID,"Invalid NVFP4 lane matmul geometry");
    uint32_t row_pad=a->mode==LIE_CUDA_QMMF_FP4?64:128;
    if(a->npad!=(((uint64_t)a->n+row_pad-1)/row_pad)*row_pad)
        return fail(e,LIE_INVALID,"Invalid NVFP4 lane matmul output-row padding");
    uint64_t groups=a->k/32,tiles=((uint64_t)a->n+63)/64;
    uint32_t sk=1;
    while(sk<32 && tiles*sk<160 && groups%(sk*2)==0 && groups/(sk*2)>=8)sk*=2;
    uint32_t bucket=a->m<=16?16:a->m<=32?32:64;
    uint32_t cluster=sk>1 && sk<=8 && a->compute_major>=9;
    uint64_t x=((uint64_t)(a->m-1)*a->x_stride+a->k)*2;
    uint64_t w=(uint64_t)a->npad*a->k/(a->mode==LIE_CUDA_QMMF_FP4?2:1);
    uint64_t scale=a->mode==LIE_CUDA_QMMF_FP4?(uint64_t)a->npad*a->k/16:
        a->mode==LIE_CUDA_QMMF_MXFP8?(uint64_t)a->npad*a->k/32:
        a->mode==LIE_CUDA_QMMF_FP8G?(uint64_t)a->npad*a->k/64*4:0;
    uint64_t cells=(uint64_t)a->m*a->n;
    if(cells>UINT64_C(2147483647)*256)
        return fail(e,LIE_RESOURCE_LIMIT,"NVFP4 lane matmul exceeds reduction grid");
    uint64_t output=cells*(a->f32?4:2);
    uint64_t part=sk>1 && !cluster?cells*sk*4:0;
    uint64_t grid=(((uint64_t)a->m+bucket-1)/bucket)*(((uint64_t)a->n+63)/64);
    if(x>SIZE_MAX || w>SIZE_MAX || scale>SIZE_MAX || output>SIZE_MAX ||
       part>SIZE_MAX || grid>INT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"NVFP4 lane matmul exceeds address space or CUDA grid");
    *out=(lie_cuda_nvfp4_qmmf_sizes){sk,bucket,cluster,x,w,scale,output,part};
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_qmmf_validate(const lie_cuda_nvfp4_qmmf_args *a,lie_cuda_nvfp4_qmmf_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_qmmf_sizes z;
    lie_status s=lie_cuda_nvfp4_qmmf_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->x,z.x_bytes,16) || !span(a->weight,z.weight_bytes,16) ||
       (z.scale_bytes && !span(a->block_scale,z.scale_bytes,16)) ||
       !span(a->output,z.output_bytes,a->f32?4:2) ||
       (z.partial_bytes && !span(a->partials,z.partial_bytes,4)))
        return fail(e,LIE_INVALID,"Invalid NVFP4 lane matmul spans or stream");
    const lie_cuda_span src[]={a->x,a->weight,a->block_scale};
    const uint64_t bytes[]={z.x_bytes,z.weight_bytes,z.scale_bytes};
    for(unsigned i=0;i<3;++i)if(bytes[i]) {
        if(overlap(src[i],bytes[i],a->output,z.output_bytes) ||
           (z.partial_bytes && overlap(src[i],bytes[i],a->partials,z.partial_bytes)))
            return fail(e,LIE_INVALID,"NVFP4 lane matmul output overlaps source");
    }
    if(z.partial_bytes && overlap(a->partials,z.partial_bytes,a->output,z.output_bytes))
        return fail(e,LIE_INVALID,"NVFP4 lane matmul partials overlap output");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_nvfp4_stage_fp8_plan(const lie_cuda_nvfp4_stage_fp8_args *a,
                                          lie_cuda_nvfp4_stage_fp8_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->npad || a->npad%64 || a->npad/64>INT32_MAX ||
       !a->k_groups || a->k_groups>65535)
        return fail(e,LIE_INVALID,"Invalid NVFP4-to-FP8 staging geometry");
    uint64_t cells=(uint64_t)a->npad*a->k_groups*64;
    if(cells>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"NVFP4-to-FP8 staging exceeds address space");
    *out=(lie_cuda_nvfp4_stage_fp8_sizes){cells/2,cells/16,cells,
        (uint64_t)a->npad*a->k_groups*2};
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_stage_fp8_validate(const lie_cuda_nvfp4_stage_fp8_args *a,
                                              lie_cuda_nvfp4_stage_fp8_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_stage_fp8_sizes z;
    lie_status s=lie_cuda_nvfp4_stage_fp8_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->words,z.words,4) || !span(a->block_scale,z.block_scale,1) ||
       !span(a->fp8,z.fp8,16) || !span(a->group_scale,z.group_scale,2))
        return fail(e,LIE_INVALID,"Invalid NVFP4-to-FP8 staging spans or stream");
    const lie_cuda_span src[]={a->words,a->block_scale},dst[]={a->fp8,a->group_scale};
    const uint64_t sn[]={z.words,z.block_scale},dn[]={z.fp8,z.group_scale};
    for(unsigned i=0;i<2;++i)for(unsigned j=0;j<2;++j)
        if(overlap(src[i],sn[i],dst[j],dn[j]))
            return fail(e,LIE_INVALID,"NVFP4-to-FP8 staging output overlaps source");
    if(overlap(dst[0],dn[0],dst[1],dn[1]))
        return fail(e,LIE_INVALID,"NVFP4-to-FP8 staging outputs overlap");
    *out=z;return LIE_OK;
}
