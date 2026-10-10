/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch Sort.cu/SortStable.cu NVIDIA selectors at9186a08b2c.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_sort.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static uint64_t aligned(uint64_t n) {return (n+15u)&~UINT64_C(15);}
static uint32_t minimum(uint32_t a,uint32_t b) {return a<b?a:b;}
lie_status lie_cuda_sort_plan(uint32_t rows,uint32_t columns,uint32_t width,uint32_t descending,
    uint32_t mode,uint32_t minimum_grid,lie_cuda_sort_sizes *out,lie_error *e) {
    uint64_t elements=(uint64_t)rows*columns;
    if(!out || !rows || rows>65535 || !columns || (width!=4 && width!=8) || descending>1 ||
       mode>1 || elements>INT32_MAX || (mode==0 && columns>4096) || (mode==1 && columns<=4096))
        return fail(e,"Invalid original CUDA sort shape or mode");
    lie_cuda_sort_sizes z={.rows=rows,.columns=columns,.scalar_bytes=width,.descending=descending,
        .mode=mode,.key_dims=rows==1?-2:2,.value_dims=-1,.elements=elements,
        .input_bytes=mode?elements*width:0,.values_bytes=elements*width,.indices_bytes=elements*8};
    z.block_y=z.grid_y=z.grid_z=1;
    if(!mode) {
        if(columns==1)z.kind=LIE_CUDA_SORT_IDENTITY;
        else if(columns<=128) {
            if(!minimum_grid)return fail(e,"Original CUDA small sort requires admitted occupancy");
            z.kind=columns<=32?LIE_CUDA_SORT_BITONIC:LIE_CUDA_SORT_WARP;
            z.sort_size=columns<=32?32:128;z.block_x=columns<=32?16:32;
            uint32_t batch=rows/minimum_grid;if(!batch)batch=1;
            z.block_y=minimum(16,batch);z.grid_x=(rows+z.block_y-1u)/z.block_y;
        } else {
            z.kind=LIE_CUDA_SORT_RADIX;z.sort_size=columns<=1024?1024:columns<=2048?2048:4096;
            z.block_x=z.sort_size/32u;z.grid_x=rows;
        }
    } else if(rows==1 || columns>=1000000) {
        z.kind=LIE_CUDA_SORT_LARGE_SEGMENTS;z.scratch_bytes=aligned((uint64_t)columns*8);
        z.block_x=1024;z.grid_x=(columns-1u)/1024u+1u;
    } else if(rows<128) {
        z.kind=LIE_CUDA_SORT_FULL_SEGMENTS;z.block_x=1024;z.grid_x=(uint32_t)((elements-1u)/1024u+1u);
        uint32_t bound=1;while(bound<rows) {bound*=2;++z.segment_bits;}
        if(!z.segment_bits)z.segment_bits=1;
        z.pairs_offset=aligned(elements*8);z.discarded_offset=aligned(z.pairs_offset+elements*8);
        z.scratch_bytes=aligned(z.discarded_offset+elements*width);
    } else {
        z.kind=LIE_CUDA_SORT_SEGMENTED;z.block_x=1024;z.grid_x=(uint32_t)((elements-1u)/1024u+1u);
        z.scratch_bytes=aligned(elements*8);
    }
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    if(!n)return !s.data && !s.bytes;
    uintptr_t p=(uintptr_t)s.data;
    return p && p%align==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
lie_status lie_cuda_sort_validate(const lie_cuda_sort_args *a,lie_cuda_sort_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,"Invalid CUDA sort ABI or stream");
    const lie_cuda_sort_sdk_plan *p=&a->sdk;
    if(p->abi_version!=1 || p->struct_bytes!=sizeof(*p) || !p->cub_version ||
       p->rows!=a->rows || p->columns!=a->columns || p->scalar_bytes!=a->scalar_bytes ||
       p->descending!=a->descending || p->mode!=a->mode)
        return fail(e,"Missing or mismatched admitted CUDA sort SDK plan");
    lie_cuda_sort_sizes z;
    lie_status status=lie_cuda_sort_plan(a->rows,a->columns,a->scalar_bytes,a->descending,
        a->mode,p->minimum_grid,&z,e);if(status!=LIE_OK)return status;
    int cub=z.kind>=LIE_CUDA_SORT_LARGE_SEGMENTS;
    int segment=z.kind==LIE_CUDA_SORT_FULL_SEGMENTS;
    if((!cub && p->primary_bytes) || (!segment && p->segment_bytes) ||
       ((z.kind==LIE_CUDA_SORT_BITONIC || z.kind==LIE_CUDA_SORT_WARP)?!p->minimum_grid:p->minimum_grid!=0))
        return fail(e,"Unexpected CUDA sort SDK storage or occupancy");
    lie_cuda_span spans[]={a->input,a->values,a->indices,a->scratch,a->primary_scratch,a->segment_scratch,a->guard};
    uint64_t bytes[]={z.input_bytes,z.values_bytes,z.indices_bytes,z.scratch_bytes,
        cub?(p->primary_bytes?p->primary_bytes:1):0,segment?(p->segment_bytes?p->segment_bytes:1):0,4};
    uint32_t aligns[]={16,16,8,16,256,256,4};
    for(uint32_t i=0;i<7;++i)if(!span(spans[i],bytes[i],aligns[i]))return fail(e,"Invalid CUDA sort loan");
    for(uint32_t i=0;i<7;++i)for(uint32_t j=i+1;j<7;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA sort loans");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_sort_i64_validate(const lie_cuda_sort_args *a,lie_cuda_sort_sizes *out,lie_error *e) {
    if(!a || a->scalar_bytes!=8)return fail(e,"Original integer sort requires signed I64 keys");
    return lie_cuda_sort_validate(a,out,e);
}
