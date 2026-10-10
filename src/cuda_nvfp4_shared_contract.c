/* SPDX-License-Identifier: MIT */
/* Shape policy follows pinned TensorFold qwen4_exp/cuda/nvfp4.py::matmul. */
#include "lie/cuda_nvfp4_shared.h"
#include <stdint.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<an:x-y<bn;
}
lie_status lie_cuda_nvfp4_shared_pack_plan(const lie_cuda_nvfp4_shared_pack_args *a,
                                          lie_cuda_nvfp4_shared_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->experts || a->experts>65535 || !a->rows || a->rows>1048576 ||
       !a->columns || a->columns>1048576 || a->rows%64 || a->columns%64 ||
       (a->scale2_count!=1 && a->scale2_count!=a->experts))
        return fail(e,LIE_INVALID,"Invalid shared NVFP4 packing geometry");
    uint64_t cells=(uint64_t)a->experts*a->rows*a->columns;
    uint64_t scales=(uint64_t)a->experts*a->rows*(a->columns/16);
    uint64_t rows=(uint64_t)a->experts*a->rows;
    if(cells/2>SIZE_MAX || scales>SIZE_MAX || rows>SIZE_MAX/4 ||
       (cells/2+255)/256>INT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Shared NVFP4 packing exceeds address space");
    *out=(lie_cuda_nvfp4_shared_pack_sizes){cells/2,scales,(uint64_t)a->scale2_count*4,
        cells/2,scales,rows*4};
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_shared_pack_validate(const lie_cuda_nvfp4_shared_pack_args *a,
                                               lie_cuda_nvfp4_shared_pack_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_shared_pack_sizes z;lie_status s=lie_cuda_nvfp4_shared_pack_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->codes,z.codes,1) || !span(a->scales,z.scales,1) ||
       !span(a->scale2,z.scale2,4) || !span(a->tiled_codes,z.tiled_codes,1) ||
       !span(a->tiled_scales,z.tiled_scales,1) || !span(a->row_scale2,z.row_scale2,4))
        return fail(e,LIE_INVALID,"Invalid shared NVFP4 packing GPU spans or stream");
    const lie_cuda_span input[]={a->codes,a->scales,a->scale2};
    const uint64_t in_bytes[]={z.codes,z.scales,z.scale2};
    const lie_cuda_span output[]={a->tiled_codes,a->tiled_scales,a->row_scale2};
    const uint64_t out_bytes[]={z.tiled_codes,z.tiled_scales,z.row_scale2};
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)
        if(overlap(input[i],in_bytes[i],output[j],out_bytes[j]))
            return fail(e,LIE_INVALID,"Shared NVFP4 packing output overlaps input");
    for(unsigned i=0;i<3;++i)for(unsigned j=i+1;j<3;++j)
        if(overlap(output[i],out_bytes[i],output[j],out_bytes[j]))
            return fail(e,LIE_INVALID,"Shared NVFP4 packing outputs overlap");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_nvfp4_shared_plan(const lie_cuda_nvfp4_shared_args *a,
                                      lie_cuda_nvfp4_shared_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->m || !a->n || !a->k || a->n%64 || a->k%64 ||
       a->m>1048576 || a->n>1048576 || a->k>1048576 ||
       a->x_stride<a->k || a->x_stride>1048576 || a->packed>1 || a->f32>1)
        return fail(e,LIE_INVALID,"Invalid shared FP4 matmul geometry");
    uint32_t bm=a->m<=16?16:a->m<=32?32:a->m<=64?64:128;
    uint32_t sk=1;
    /* split_for applies SHAPES16's split choice for every row bucket.
     * Its GPI/warp/stage overrides apply only when bucket(m)==16. */
    if(a->n==2560 && a->k==640)sk=8;
    else if(!(a->k==2560 && (a->n==640 || a->n==1280))) {
        uint32_t tiles=a->n/64,blocks=a->k/16;
        while(sk<32 && tiles*sk<160 && blocks%(sk*2)==0 && blocks/(sk*2)>=4)sk*=2;
    }
    uint32_t per=(a->k/16)/sk;
    uint32_t want=bm==16?4:bm==128?1:2;
    uint32_t gpi=1;
    for(uint32_t g=want;g>=1;g/=2)if(per%g==0){gpi=g;break;}
    uint64_t x=((uint64_t)(a->m-1)*a->x_stride+a->k)*2;
    uint64_t weight=(uint64_t)a->n*a->k*(a->packed?1:4)/2;
    uint64_t scale=(uint64_t)(a->k/16)*a->n*(a->packed?1:4);
    uint64_t scale2=(uint64_t)a->n*4,cells=(uint64_t)a->m*a->n;
    uint64_t output=cells*(a->f32?4:2),partials=sk>1?cells*sk*4:0;
    uint64_t grid=((uint64_t)a->m+bm-1)/bm*(a->n/64)*sk;
    if(x>SIZE_MAX || weight>SIZE_MAX || scale>SIZE_MAX || scale2>SIZE_MAX ||
       output>SIZE_MAX || partials>SIZE_MAX || grid>UINT32_MAX || cells>UINT32_MAX*256ull)
        return fail(e,LIE_RESOURCE_LIMIT,"Shared FP4 matmul exceeds address space or CUDA grid");
    *out=(lie_cuda_nvfp4_shared_sizes){sk,bm,gpi,bm==128?8:4,bm<=32?3:2,
        x,weight,scale,scale2,output,partials};
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_shared_validate(const lie_cuda_nvfp4_shared_args *a,
                                          lie_cuda_nvfp4_shared_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_shared_sizes z;
    lie_status s=lie_cuda_nvfp4_shared_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->x,z.x_bytes,2) ||
       !span(a->weight,z.weight_bytes,a->packed?1:2) ||
       !span(a->scale,z.scale_bytes,a->packed?1:4) ||
       !span(a->scale2,z.scale2_bytes,4) ||
       !span(a->output,z.output_bytes,a->f32?4:2) ||
       (z.partial_bytes && !span(a->partials,z.partial_bytes,4)))
        return fail(e,LIE_INVALID,"Invalid shared FP4 GPU spans or stream");
    const lie_cuda_span input[]={a->x,a->weight,a->scale,a->scale2};
    const uint64_t bytes[]={z.x_bytes,z.weight_bytes,z.scale_bytes,z.scale2_bytes};
    for(unsigned i=0;i<4;++i) {
        if(overlap(input[i],bytes[i],a->output,z.output_bytes) ||
           (z.partial_bytes && overlap(input[i],bytes[i],a->partials,z.partial_bytes)))
            return fail(e,LIE_INVALID,"Shared FP4 output overlaps input");
    }
    if(z.partial_bytes && overlap(a->partials,z.partial_bytes,a->output,z.output_bytes))
        return fail(e,LIE_INVALID,"Shared FP4 partials overlap output");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_nvfp4_shared_act_validate(const lie_cuda_nvfp4_shared_act_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || !a->width || a->rows>1048576 || a->width>1048576 ||
       (uint64_t)a->rows*a->width>UINT32_MAX*256ull || !a->stream)
        return fail(e,LIE_INVALID,"Invalid shared expert activation geometry or stream");
    uint64_t input=(uint64_t)a->rows*a->width*4,output=input/2;
    if(!span(a->gate_up,input,2) || !span(a->activation,output,2) ||
       overlap(a->gate_up,input,a->activation,output))
        return fail(e,LIE_INVALID,"Invalid shared expert activation GPU spans");
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_slot_copy_validate(const lie_cuda_nvfp4_slot_copy_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || !a->width || a->rows>1048576 || a->width>1048576 ||
       a->slots<2 || a->slots>1024 || a->slot>=a->slots ||
       (a->scalar_bytes!=2 && a->scalar_bytes!=4) || !a->stream ||
       (uint64_t)a->rows*a->width>UINT32_MAX*256ull)
        return fail(e,LIE_INVALID,"Invalid shared expert slot copy geometry or stream");
    uint64_t source=(uint64_t)a->rows*a->width*a->scalar_bytes;
    uint64_t destination=(((uint64_t)(a->rows-1)*a->slots+a->slot)*a->width+
        a->width)*a->scalar_bytes;
    if(!span(a->source,source,a->scalar_bytes) ||
       !span(a->pairs,destination,a->scalar_bytes) ||
       overlap(a->source,source,a->pairs,destination))
        return fail(e,LIE_INVALID,"Invalid shared expert slot copy GPU spans");
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_slot_bf16_f32_validate(const lie_cuda_nvfp4_slot_bf16_f32_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || !a->width || a->rows>1048576 || a->width>1048576 ||
       a->slots<2 || a->slots>1024 || a->slot>=a->slots || !a->stream ||
       (uint64_t)a->rows*a->width>UINT32_MAX*256ull)
        return fail(e,LIE_INVALID,"Invalid shared expert BF16 to F32 slot geometry or stream");
    uint64_t source=(uint64_t)a->rows*a->width*2;
    uint64_t destination=(((uint64_t)(a->rows-1)*a->slots+a->slot)*a->width+
        a->width)*4;
    if(!span(a->source,source,2) || !span(a->pairs,destination,4) ||
       overlap(a->source,source,a->pairs,destination))
        return fail(e,LIE_INVALID,"Invalid shared expert BF16 to F32 slot spans");
    return LIE_OK;
}
