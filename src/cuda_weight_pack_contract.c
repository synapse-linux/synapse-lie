/* SPDX-License-Identifier: MIT */
#include "lie/cuda_weight_pack.h"
#include "lie/nvfp4_expert.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int span(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%alignment) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<n:x-y<m;
}
static lie_status planes(const lie_cuda_span src[3],const uint64_t sn[3],
    const lie_cuda_span dst[3],const uint64_t dn[3],lie_error *e) {
    const unsigned alignment[]={4,2,2};
    for(unsigned i=0;i<3;++i) {
        if(!span(src[i],sn[i],alignment[i]) || !span(dst[i],dn[i],alignment[i]))
            return fail(e,LIE_INVALID,"Invalid CUDA weight packing plane");
        for(unsigned j=0;j<i;++j)if(overlap(dst[i],dn[i],dst[j],dn[j]))
            return fail(e,LIE_INVALID,"CUDA weight packing output planes overlap");
        for(unsigned j=0;j<3;++j)if(overlap(dst[i],dn[i],src[j],sn[j]))
            return fail(e,LIE_INVALID,"CUDA weight packing output overlaps a source plane");
    }
    return LIE_OK;
}
lie_status lie_cuda_weight_pack_plan(const lie_cuda_weight_pack_args *a,lie_cuda_weight_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>1048576 ||
       !a->columns || a->columns>1048576 || (a->layout!=LIE_CUDA_WEIGHT_FRAGMENT && a->layout!=LIE_CUDA_WEIGHT_TILED))
        return fail(e,LIE_INVALID,"Invalid CUDA matrix packing geometry");
    lie_cuda_weight_pack_sizes sizes;lie_status s=lie_affine4_plan(a->rows,a->columns,0,&sizes.raw,e);if(s!=LIE_OK)return s;
    s=a->layout==LIE_CUDA_WEIGHT_FRAGMENT?lie_affine4_plan(a->rows,a->columns,1,&sizes.packed,e):
        lie_affine4_tiled_plan(a->rows,a->columns,&sizes.packed,e);
    if(s!=LIE_OK)return s;
    if(sizes.packed.words_bytes/4>UINT64_C(2147483647)*256)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA matrix packing launch exceeds grid limits");
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_weight_pack_validate(const lie_cuda_weight_pack_args *a,lie_cuda_weight_pack_sizes *out,lie_error *e) {
    lie_cuda_weight_pack_sizes sizes;lie_status s=lie_cuda_weight_pack_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream)return fail(e,LIE_INVALID,"Missing CUDA matrix packing stream or plan output");
    lie_cuda_span src[]={a->words,a->scales,a->biases},dst[]={a->out_words,a->out_scales,a->out_biases};
    uint64_t sn[]={sizes.raw.words_bytes,sizes.raw.biases_offset-sizes.raw.scales_offset,sizes.raw.bytes-sizes.raw.biases_offset};
    uint64_t dn[]={sizes.packed.words_bytes,sizes.packed.biases_offset-sizes.packed.scales_offset,sizes.packed.bytes-sizes.packed.biases_offset};
    s=planes(src,sn,dst,dn,e);if(s==LIE_OK)*out=sizes;return s;
}
lie_status lie_cuda_weight_stack_plan(const lie_cuda_weight_stack_args *a,lie_affine4_layout *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->count || a->count>64 ||
       !a->parts || (uintptr_t)a->parts%_Alignof(lie_cuda_weight_stack_part) || !a->columns || a->columns>1048576)
        return fail(e,LIE_INVALID,"Invalid CUDA matrix stack geometry");
    uint32_t rows=0;
    for(uint32_t i=0;i<a->count;++i) {
        /* This concatenates complete expert arrays, not a single projection.
         * The affine layout checks byte addressability after the checked sum. */
        if(!a->parts[i].rows || a->parts[i].rows>UINT32_MAX-127-rows)
            return fail(e,LIE_RESOURCE_LIMIT,"CUDA stacked rows exceed the model preparation bound");
        rows+=a->parts[i].rows;
    }
    return lie_affine4_plan(rows,a->columns,0,out,e);
}
lie_status lie_cuda_weight_stack_validate(const lie_cuda_weight_stack_args *a,lie_affine4_layout *out,lie_error *e) {
    lie_affine4_layout total;lie_status s=lie_cuda_weight_stack_plan(a,&total,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream)return fail(e,LIE_INVALID,"Missing CUDA matrix stack stream or plan output");
    lie_cuda_span dst[]={a->words,a->scales,a->biases};
    uint64_t dn[]={total.words_bytes,total.biases_offset-total.scales_offset,total.bytes-total.biases_offset};
    const unsigned alignment[]={4,2,2};
    for(unsigned i=0;i<3;++i) {
        if(!span(dst[i],dn[i],alignment[i]))return fail(e,LIE_INVALID,"Invalid CUDA stacked output plane");
        for(unsigned j=0;j<i;++j)if(overlap(dst[i],dn[i],dst[j],dn[j]))
            return fail(e,LIE_INVALID,"CUDA stacked output planes overlap");
    }
    for(uint32_t i=0;i<a->count;++i) {
        lie_affine4_layout raw;s=lie_affine4_plan(a->parts[i].rows,a->columns,0,&raw,e);if(s!=LIE_OK)return s;
        lie_cuda_span src[]={a->parts[i].words,a->parts[i].scales,a->parts[i].biases};
        uint64_t sn[]={raw.words_bytes,raw.biases_offset-raw.scales_offset,raw.bytes-raw.biases_offset};
        for(unsigned j=0;j<3;++j) {
            if(!span(src[j],sn[j],alignment[j]))return fail(e,LIE_INVALID,"Invalid CUDA stacked source plane");
            for(unsigned k=0;k<3;++k)if(overlap(dst[k],dn[k],src[j],sn[j]))
                return fail(e,LIE_INVALID,"CUDA stacked output overlaps an input plane");
        }
    }
    *out=total;return LIE_OK;
}
lie_status lie_cuda_expert_pack_plan(const lie_cuda_expert_pack_args *a,lie_cuda_expert_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->experts || a->experts>65535 ||
       !a->rows || a->rows%32 || a->rows/32>65535 || !a->columns || a->columns>1048576 ||
       (a->group!=32 && a->group!=64) || a->columns%a->group)
        return fail(e,LIE_INVALID,"Invalid original CUDA expert packing geometry");
    uint64_t rows=(uint64_t)a->experts*a->rows,words=rows*(a->columns/2),params=rows*(a->columns/a->group)*2;
    uint64_t blocks=(rows/32)*(a->columns/a->group);uint32_t block_bytes=(128*(a->group/32)+32)*4;
    if(blocks>SIZE_MAX/block_bytes || words>SIZE_MAX || params>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA expert packing exceeds address space");
    *out=(lie_cuda_expert_pack_sizes){words,params,blocks*block_bytes,blocks,block_bytes};return LIE_OK;
}
lie_status lie_cuda_expert_pack_validate(const lie_cuda_expert_pack_args *a,lie_cuda_expert_pack_sizes *out,lie_error *e) {
    lie_cuda_expert_pack_sizes sizes;lie_status s=lie_cuda_expert_pack_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream)return fail(e,LIE_INVALID,"Missing CUDA expert packing stream or plan output");
    lie_cuda_span src[]={a->words,a->scales,a->biases};uint64_t n[]={sizes.words,sizes.parameters,sizes.parameters};
    if(!span(a->output,sizes.output,4))return fail(e,LIE_INVALID,"Invalid CUDA packed expert output");
    for(unsigned i=0;i<3;++i)if(!span(src[i],n[i],i?2:4) || overlap(src[i],n[i],a->output,sizes.output))
        return fail(e,LIE_INVALID,"Invalid or overlapping CUDA expert packing input");
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_expert_stack_validate(const lie_cuda_expert_stack_args *a,lie_cuda_expert_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->matrices || a->matrices>2 || !a->stream)
        return fail(e,LIE_INVALID,"Invalid CUDA original expert stack");
    lie_cuda_expert_pack_args shape={.abi_version=1,.struct_bytes=sizeof(shape),.experts=a->experts,
        .rows=a->rows,.columns=a->columns,.group=a->group};
    lie_cuda_expert_pack_sizes sizes;lie_status s=lie_cuda_expert_pack_plan(&shape,&sizes,e);if(s!=LIE_OK)return s;
    if(sizes.output>SIZE_MAX/a->matrices || !span(a->output,sizes.output*a->matrices,4))
        return fail(e,LIE_INVALID,"Invalid CUDA original expert stack destination");
    for(uint32_t i=0;i<a->matrices;++i)if(!span(a->input[i],sizes.output,4) ||
        overlap(a->input[i],sizes.output,a->output,sizes.output*a->matrices))
        return fail(e,LIE_INVALID,"Invalid or overlapping CUDA original expert stack input");
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_nvfp4_expert_pack_plan(const lie_cuda_nvfp4_expert_pack_args *a,
                                           lie_cuda_nvfp4_expert_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->experts || a->experts>65535 ||
       !a->rows || a->rows/32>65535 || !a->columns || a->columns/32>65535)
        return fail(e,LIE_INVALID,"Invalid CUDA NVFP4 expert packing request");
    size_t each;lie_status s=lie_nvfp4_expert_bytes(a->rows,a->columns,1,&each,e);if(s!=LIE_OK)return s;
    uint64_t values=(uint64_t)a->experts*a->rows*a->columns;
    if((uint64_t)each>SIZE_MAX/a->experts || values/2>SIZE_MAX || values/16>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA NVFP4 expert pack exceeds address space");
    *out=(lie_cuda_nvfp4_expert_pack_sizes){
        .codes=values/2,.scales=values/16,.output=(uint64_t)each*a->experts,
        .blocks=(uint64_t)a->experts*(a->rows/32)*(a->columns/32)
    };
    return LIE_OK;
}
lie_status lie_cuda_nvfp4_expert_pack_validate(const lie_cuda_nvfp4_expert_pack_args *a,
                                               lie_cuda_nvfp4_expert_pack_sizes *out,lie_error *e) {
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_pack_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->codes,sizes.codes,1) || !span(a->scales,sizes.scales,1) ||
       !span(a->output,sizes.output,4) ||
       overlap(a->codes,sizes.codes,a->output,sizes.output) ||
       overlap(a->scales,sizes.scales,a->output,sizes.output))
        return fail(e,LIE_INVALID,"Invalid CUDA NVFP4 expert source, output or stream");
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_nvfp4_expert_stack_validate(const lie_cuda_nvfp4_expert_stack_args *a,
                                                lie_cuda_nvfp4_expert_pack_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,LIE_INVALID,"Invalid CUDA NVFP4 expert stack request");
    lie_cuda_nvfp4_expert_pack_args shape={.abi_version=1,.struct_bytes=sizeof(shape),
        .experts=a->experts,.rows=a->rows,.columns=a->columns};
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_pack_plan(&shape,&sizes,e);if(s!=LIE_OK)return s;
    if(sizes.output>SIZE_MAX/2 || !span(a->gate,sizes.output,4) || !span(a->up,sizes.output,4) ||
       !span(a->output,sizes.output*2,4) ||
       overlap(a->gate,sizes.output,a->output,sizes.output*2) ||
       overlap(a->up,sizes.output,a->output,sizes.output*2))
        return fail(e,LIE_INVALID,"Invalid CUDA NVFP4 expert stack spans");
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_bf16_fp4_table_plan(const lie_cuda_bf16_fp4_table_args *a,
                                       lie_cuda_bf16_fp4_table_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || !a->columns || a->rows%64 || a->columns%64)
        return fail(e,LIE_INVALID,"Invalid BF16 shared-expert FP4 table geometry");
    uint64_t cells=(uint64_t)a->rows*a->columns;
    if(cells>SIZE_MAX/2 || cells>UINT64_C(2147483647)*256)
        return fail(e,LIE_RESOURCE_LIMIT,"BF16 shared-expert FP4 table exceeds address space or grid");
    *out=(lie_cuda_bf16_fp4_table_sizes){
        .input=cells*2,.tiled=cells*2,.scale=(cells/16)*4,.scale2=(uint64_t)a->rows*4
    };
    return LIE_OK;
}
lie_status lie_cuda_bf16_fp4_table_validate(const lie_cuda_bf16_fp4_table_args *a,
                                           lie_cuda_bf16_fp4_table_sizes *out,lie_error *e) {
    lie_cuda_bf16_fp4_table_sizes sizes;
    lie_status s=lie_cuda_bf16_fp4_table_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->input,sizes.input,2) || !span(a->tiled,sizes.tiled,2) ||
       !span(a->scale,sizes.scale,4) || !span(a->scale2,sizes.scale2,4))
        return fail(e,LIE_INVALID,"Invalid BF16 shared-expert FP4 table spans or stream");
    lie_cuda_span dst[]={a->tiled,a->scale,a->scale2};
    uint64_t bytes[]={sizes.tiled,sizes.scale,sizes.scale2};
    for(unsigned i=0;i<3;++i) {
        if(overlap(a->input,sizes.input,dst[i],bytes[i]))
            return fail(e,LIE_INVALID,"BF16 shared-expert FP4 output overlaps input");
        for(unsigned j=0;j<i;++j)if(overlap(dst[j],bytes[j],dst[i],bytes[i]))
            return fail(e,LIE_INVALID,"BF16 shared-expert FP4 outputs overlap");
    }
    *out=sizes;return LIE_OK;
}
lie_status lie_cuda_weight_bf16_cast_validate(const lie_cuda_weight_bf16_cast_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream || !a->count ||
       (a->dtype!=LIE_WEIGHT_BF16 && a->dtype!=LIE_WEIGHT_F16 &&
        a->dtype!=LIE_WEIGHT_F32 && a->dtype!=LIE_WEIGHT_F8_E4M3))
        return fail(e,LIE_INVALID,"Invalid ModelOpt BF16 cast request");
    uint64_t in_bytes=(uint64_t)a->count*(a->dtype==LIE_WEIGHT_F32?4:
                                         a->dtype==LIE_WEIGHT_F8_E4M3?1:2);
    uint64_t out_bytes=(uint64_t)a->count*2;
    if(!span(a->input,in_bytes,a->dtype==LIE_WEIGHT_F32?4:
                                    a->dtype==LIE_WEIGHT_F8_E4M3?1:2) ||
       !span(a->output,out_bytes,2) ||
       overlap(a->input,in_bytes,a->output,out_bytes))
        return fail(e,LIE_INVALID,"Invalid ModelOpt BF16 cast spans");
    return LIE_OK;
}
lie_status lie_cuda_weight_plain_f32_validate(const lie_cuda_weight_plain_f32_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream ||
       !a->count || a->count>1048576 ||
       (a->dtype!=LIE_WEIGHT_BF16 && a->dtype!=LIE_WEIGHT_F16 &&
        a->dtype!=LIE_WEIGHT_F32 && a->dtype!=LIE_WEIGHT_F8_E4M3))
        return fail(e,LIE_INVALID,"Invalid ModelOpt plain F32 cast request");
    uint64_t in_bytes=(uint64_t)a->count*(a->dtype==LIE_WEIGHT_F32?4:
                                         a->dtype==LIE_WEIGHT_F8_E4M3?1:2);
    uint64_t out_bytes=(uint64_t)a->count*4;
    if(!span(a->input,in_bytes,a->dtype==LIE_WEIGHT_F32?4:
                                    a->dtype==LIE_WEIGHT_F8_E4M3?1:2) ||
       !span(a->output,out_bytes,4) || overlap(a->input,in_bytes,a->output,out_bytes))
        return fail(e,LIE_INVALID,"Invalid ModelOpt plain F32 cast spans");
    return LIE_OK;
}
lie_status lie_cuda_mxfp8_face_plan(const lie_cuda_mxfp8_face_args *a,
                                    lie_cuda_mxfp8_face_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || a->rows>UINT32_MAX-127 || !a->columns || a->columns%64)
        return fail(e,LIE_INVALID,"Invalid MXFP8 face geometry");
    uint32_t padded=(a->rows+127u)&~127u;
    uint64_t input=(uint64_t)a->rows*a->columns,packed=(uint64_t)padded*a->columns;
    if(input>SIZE_MAX || packed>SIZE_MAX || packed>UINT64_C(2147483647)*256)
        return fail(e,LIE_RESOURCE_LIMIT,"MXFP8 face exceeds address space or CUDA grid");
    *out=(lie_cuda_mxfp8_face_sizes){.padded_rows=padded,.weight=input,
        .scale=input/32,.out_weight=packed,.out_scale=packed/32};
    return LIE_OK;
}
lie_status lie_cuda_mxfp8_face_validate(const lie_cuda_mxfp8_face_args *a,
                                        lie_cuda_mxfp8_face_sizes *out,lie_error *e) {
    lie_cuda_mxfp8_face_sizes z;
    lie_status s=lie_cuda_mxfp8_face_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->weight,z.weight,1) || !span(a->scale,z.scale,1) ||
       !span(a->out_weight,z.out_weight,1) || !span(a->out_scale,z.out_scale,1))
        return fail(e,LIE_INVALID,"Invalid MXFP8 face spans or stream");
    const lie_cuda_span inputs[]={a->weight,a->scale},outputs[]={a->out_weight,a->out_scale};
    const uint64_t in_bytes[]={z.weight,z.scale},out_bytes[]={z.out_weight,z.out_scale};
    for(unsigned i=0;i<2;++i)for(unsigned j=0;j<2;++j)
        if(overlap(inputs[i],in_bytes[i],outputs[j],out_bytes[j]))
            return fail(e,LIE_INVALID,"MXFP8 face output overlaps source");
    if(overlap(outputs[0],out_bytes[0],outputs[1],out_bytes[1]))
        return fail(e,LIE_INVALID,"MXFP8 face output planes overlap");
    *out=z;return LIE_OK;
}
static uint32_t fp8_block_scale_bytes(uint32_t dtype) {
    switch(dtype) {
    case LIE_WEIGHT_BOOL:case LIE_WEIGHT_U8:case LIE_WEIGHT_I8:
    case LIE_WEIGHT_F8_E4M3:return 1;
    case LIE_WEIGHT_U16:case LIE_WEIGHT_I16:case LIE_WEIGHT_F16:
    case LIE_WEIGHT_BF16:return 2;
    case LIE_WEIGHT_U32:case LIE_WEIGHT_I32:case LIE_WEIGHT_F32:return 4;
    case LIE_WEIGHT_U64:case LIE_WEIGHT_I64:case LIE_WEIGHT_F64:return 8;
    default:return 0;
    }
}
lie_status lie_cuda_fp8_block_expand_plan(const lie_cuda_fp8_block_expand_args *a,
                                          lie_cuda_fp8_block_expand_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows ||
       !a->columns || a->columns%128 || !fp8_block_scale_bytes(a->dtype))
        return fail(e,LIE_INVALID,"Invalid FP8 block scale expansion geometry or dtype");
    uint64_t blocks=((uint64_t)a->rows+127)/128*(a->columns/128);
    uint64_t rows=(uint64_t)a->rows*(a->columns/64);
    uint64_t source=blocks*fp8_block_scale_bytes(a->dtype),target=rows*4;
    if(source>SIZE_MAX || target>SIZE_MAX || rows>UINT64_C(2147483647)*256)
        return fail(e,LIE_RESOURCE_LIMIT,"FP8 block scale expansion exceeds address space or grid");
    *out=(lie_cuda_fp8_block_expand_sizes){.scale_inv=source,.row_scales=target};return LIE_OK;
}
lie_status lie_cuda_fp8_block_expand_validate(const lie_cuda_fp8_block_expand_args *a,
                                              lie_cuda_fp8_block_expand_sizes *out,lie_error *e) {
    lie_cuda_fp8_block_expand_sizes z;
    lie_status s=lie_cuda_fp8_block_expand_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->scale_inv,z.scale_inv,fp8_block_scale_bytes(a->dtype)) ||
       !span(a->row_scales,z.row_scales,4) || overlap(a->scale_inv,z.scale_inv,a->row_scales,z.row_scales))
        return fail(e,LIE_INVALID,"Invalid FP8 block scale expansion spans or stream");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_fp8_block_face_plan(const lie_cuda_fp8_block_face_args *a,
                                        lie_cuda_fp8_block_face_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || a->rows>UINT32_MAX-127 || !a->columns || a->columns%64)
        return fail(e,LIE_INVALID,"Invalid FP8 block face geometry");
    uint32_t padded=(a->rows+127u)&~127u;
    uint64_t input=(uint64_t)a->rows*a->columns,packed=(uint64_t)padded*a->columns;
    if(input>SIZE_MAX || packed>SIZE_MAX || packed>UINT64_C(2147483647)*256 ||
       packed/64>SIZE_MAX/4)
        return fail(e,LIE_RESOURCE_LIMIT,"FP8 block face exceeds address space or CUDA grid");
    *out=(lie_cuda_fp8_block_face_sizes){.padded_rows=padded,.weight=input,
        .row_scales=input/64*4,.out_weight=packed,.out_scale=packed/64*4};
    return LIE_OK;
}
lie_status lie_cuda_fp8_block_face_validate(const lie_cuda_fp8_block_face_args *a,
                                            lie_cuda_fp8_block_face_sizes *out,lie_error *e) {
    lie_cuda_fp8_block_face_sizes z;
    lie_status s=lie_cuda_fp8_block_face_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->weight,z.weight,1) ||
       !span(a->row_scales,z.row_scales,4) ||
       !span(a->out_weight,z.out_weight,1) || !span(a->out_scale,z.out_scale,4))
        return fail(e,LIE_INVALID,"Invalid FP8 block face spans or stream");
    const lie_cuda_span inputs[]={a->weight,a->row_scales},outputs[]={a->out_weight,a->out_scale};
    const uint64_t in_bytes[]={z.weight,z.row_scales},out_bytes[]={z.out_weight,z.out_scale};
    for(unsigned i=0;i<2;++i)for(unsigned j=0;j<2;++j)
        if(overlap(inputs[i],in_bytes[i],outputs[j],out_bytes[j]))
            return fail(e,LIE_INVALID,"FP8 block face output overlaps source");
    if(overlap(outputs[0],out_bytes[0],outputs[1],out_bytes[1]))
        return fail(e,LIE_INVALID,"FP8 block face output planes overlap");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_weight_norm_validate(const lie_cuda_weight_norm_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream ||
       !a->count || a->count>1048576 || a->add_one>1)
        return fail(e,LIE_INVALID,"Invalid CUDA original weight normalization geometry");
    uint64_t input=(uint64_t)a->count*2,output=(uint64_t)a->count*4;
    if(!span(a->input,input,2) || !span(a->output,output,4) || overlap(a->input,input,a->output,output))
        return fail(e,LIE_INVALID,"Invalid or overlapping CUDA weight normalization spans");
    if(a->add_one) {
        if(!span(a->intermediate,output,4) || overlap(a->intermediate,output,a->input,input) ||
           overlap(a->intermediate,output,a->output,output))
            return fail(e,LIE_INVALID,"Invalid separate original CUDA norm intermediate");
    } else if(a->intermediate.data || a->intermediate.bytes)
        return fail(e,LIE_INVALID,"SCALE CUDA norm must not supply an unused intermediate");
    return LIE_OK;
}
lie_status lie_cuda_weight_dequantize_validate(const lie_cuda_weight_dequantize_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream ||
       !a->rows || a->rows>1048576 || !a->columns || a->columns>1048576 ||
       (uint64_t)a->rows*a->columns>UINT64_C(2147483647)*256)
        return fail(e,LIE_INVALID,"Invalid original CUDA weight dequantization geometry");
    lie_affine4_layout raw;lie_status s=lie_affine4_plan(a->rows,a->columns,0,&raw,e);if(s!=LIE_OK)return s;
    uint64_t count=(uint64_t)a->rows*a->columns;
    lie_cuda_span buffers[]={a->words,a->scales,a->biases,a->product,a->sum,a->output};
    uint64_t bytes[]={raw.words_bytes,raw.biases_offset-raw.scales_offset,raw.bytes-raw.biases_offset,
        count*4,count*4,count*2};
    const unsigned align[]={4,2,2,4,4,2};
    for(unsigned i=0;i<6;++i) {
        if(!span(buffers[i],bytes[i],align[i]))return fail(e,LIE_INVALID,"Invalid original CUDA dequantization span");
        for(unsigned j=0;j<i;++j)if(overlap(buffers[i],bytes[i],buffers[j],bytes[j]))
            return fail(e,LIE_INVALID,"Original CUDA dequantization spans overlap");
    }
    return LIE_OK;
}
lie_status lie_cuda_weight_norm_cast_validate(const lie_cuda_weight_norm_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream || !a->count || a->count>1048576 || a->add_one>1)
        return fail(e,LIE_INVALID,"Invalid original norm cast geometry");
    lie_cuda_span output=a->add_one?a->intermediate:a->output;
    uint64_t input=(uint64_t)a->count*2,bytes=(uint64_t)a->count*4;
    if(!span(a->input,input,2) || !span(output,bytes,4) || overlap(a->input,input,output,bytes))
        return fail(e,LIE_INVALID,"Invalid original norm cast consumed spans");
    return LIE_OK;
}
lie_status lie_cuda_weight_norm_add_validate(const lie_cuda_weight_norm_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream || !a->count || a->count>1048576 || a->add_one>1)
        return fail(e,LIE_INVALID,"Invalid original norm add geometry");
    if(!a->add_one)return LIE_OK;
    uint64_t bytes=(uint64_t)a->count*4;
    if(!span(a->intermediate,bytes,4) || !span(a->output,bytes,4) || overlap(a->intermediate,bytes,a->output,bytes))
        return fail(e,LIE_INVALID,"Invalid original norm add consumed spans");
    return LIE_OK;
}
