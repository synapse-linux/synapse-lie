/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch TensorTopK.cu/SortingCommon.cuh NVIDIA selectors at9186a08b2c.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_topk.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static uint64_t aligned(uint64_t n) {return (n+15u)&~UINT64_C(15);}
static uint32_t minimum(uint32_t a,uint32_t b) {return a<b?a:b;}
static uint64_t div_up(uint64_t a,uint64_t b) {return a/b+(a%b!=0);}
lie_status lie_cuda_topk_sort_plan(uint32_t rows,uint32_t k,lie_cuda_topk_sort_sizes *out,lie_error *e) {
    if(!out || !rows || rows>LIE_CUDA_TOPK_MAX_ROWS || k<=128 || k>4096)
        return fail(e,"Original CUDA medium radix sort requires129..4096 candidates");
    uint32_t size=k<=1024?1024:k<=2048?2048:4096;
    lie_cuda_topk_sort_sizes z={rows,k,size,size/32u,32u,rows,1,1,rows==1?-2:2,-1};
    *out=z;return LIE_OK;
}
static lie_status plan(uint32_t rows,uint32_t columns,uint32_t k,uint32_t largest,
    uint32_t value_bytes,const lie_cuda_topk_device *device,lie_cuda_topk_sizes *out,lie_error *e) {
    if(!device || !out || !rows || rows>LIE_CUDA_TOPK_MAX_ROWS || !columns || !k || k>columns || largest>1 ||
       (uint64_t)rows*columns*value_bytes>(uint64_t)INT32_MAX+value_bytes-1u)
        return fail(e,"Invalid CUDA top-k shape");
    lie_cuda_topk_sizes z={0};z.rows=rows;z.columns=columns;z.k=k;z.largest=largest;
    z.tensor_dims=rows==1?1:2;
    /* Original should_use_multiblock, including whole main/MTP cohorts. */
    z.multiblock=(rows<=20 && columns>=20000) ||
        (rows>20 && rows<=40 && columns>=10000) ||
        (rows>40 && rows<=80 && columns>=8000) ||
        (rows>80 && rows<200 && columns>=5000) ||
        (rows>=200 && rows<800 && columns>=3000) ||
        (rows>=800 && rows<=4000 && columns>=800) ||
        (rows>4000 && columns>=400);
    z.input_bytes=(uint64_t)rows*columns*value_bytes;
    z.values_bytes=(uint64_t)rows*k*value_bytes;z.indices_bytes=(uint64_t)rows*k*8;
    if(z.multiblock) {
        uint32_t blocks=minimum(device->registers_per_multiprocessor/(40u*256u),device->max_blocks_per_multiprocessor);
        if(!device->multiprocessors || !blocks)return fail(e,"Invalid CUDA top-k occupancy attributes");
        uint64_t denominator=(uint64_t)device->multiprocessors*blocks*256u;
        if(denominator>INT32_MAX)return fail(e,"Invalid CUDA top-k occupancy extent");
        uint64_t items=div_up((uint64_t)rows*columns,denominator);
        z.items_per_thread=items<4?4:items>64?64:(uint32_t)items;
        z.block_threads=256;z.blocks_per_slice=(uint32_t)div_up(columns,z.items_per_thread*256u);
        z.num_blocks=rows*z.blocks_per_slice;
        z.ks_offset=aligned((uint64_t)rows*value_bytes);
        z.desired_offset=aligned(z.ks_offset+(uint64_t)rows*8);
        z.counts_offset=aligned(z.desired_offset+(uint64_t)rows*2*value_bytes);
        z.cumsum_offset=aligned(z.counts_offset+(uint64_t)z.num_blocks*256*2);
        z.within_offset=aligned(z.cumsum_offset+(uint64_t)rows*256*4);
        z.kth_counts_offset=aligned(z.within_offset+(uint64_t)z.num_blocks*4);
        z.scratch_bytes=aligned(z.kth_counts_offset+(uint64_t)z.num_blocks*4);
    } else {
        z.block_threads=minimum((uint32_t)div_up(columns,32)*32,1024);z.num_blocks=rows;
    }
    uint64_t tiles=z.num_blocks;
    z.grid_x=tiles>65535?65535:(uint32_t)tiles;z.grid_y=z.grid_z=1;
    if(tiles>65535) {
        tiles=div_up(tiles,65535);z.grid_y=tiles>65535?65535:(uint32_t)tiles;
        if(tiles>65535) {tiles=div_up(tiles,65535);z.grid_z=tiles>65535?65535:(uint32_t)tiles;}
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_topk_plan(uint32_t rows,uint32_t columns,uint32_t k,uint32_t largest,
    const lie_cuda_topk_device *device,lie_cuda_topk_sizes *out,lie_error *e) {
    return plan(rows,columns,k,largest,4,device,out,e);
}
lie_status lie_cuda_topk_f64_plan(uint32_t rows,uint32_t columns,uint32_t k,uint32_t largest,
    const lie_cuda_topk_device *device,lie_cuda_topk_sizes *out,lie_error *e) {
    return plan(rows,columns,k,largest,8,device,out,e);
}
lie_status lie_cuda_topk_i64_plan(uint32_t rows,uint32_t columns,uint32_t k,uint32_t largest,
    const lie_cuda_topk_device *device,lie_cuda_topk_sizes *out,lie_error *e) {
    return plan(rows,columns,k,largest,8,device,out,e);
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    if(!n)return 1;
    uintptr_t p=(uintptr_t)s.data;
    return p && p%align==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static lie_status validate(const lie_cuda_topk_args *a,uint32_t value_bytes,lie_cuda_topk_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_TOPK_ABI || a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,"Invalid CUDA top-k ABI or stream");
    lie_cuda_topk_sizes z;lie_status r=plan(a->rows,a->columns,a->k,a->largest,value_bytes,&a->device,&z,e);
    if(r!=LIE_OK)return r;
    uint64_t scan_bytes=0;
    if(z.multiblock) {
        if(a->scan.abi_version!=LIE_CUDA_TOPK_ABI || a->scan.struct_bytes!=sizeof(a->scan) ||
           !a->scan.cub_version || a->scan.num_blocks!=z.num_blocks ||
           a->scan.blocks_per_slice!=z.blocks_per_slice)
            return fail(e,"Missing or mismatched admitted CUDA top-k CUB plan");
        /* A zero-byte SDK plan still needs a nonnull pointer: CUB interprets
         * nullptr as a size query. Own one byte without adding a runtime query. */
        scan_bytes=a->scan.bytes?a->scan.bytes:1;
    }
    lie_cuda_span spans[]={a->input,a->values,a->indices,a->scratch,a->scan_scratch,a->guard};
    uint64_t bytes[]={z.input_bytes,z.values_bytes,z.indices_bytes,z.scratch_bytes,scan_bytes,4};
    uint32_t align[]={16,16,8,16,256,4};
    for(uint32_t i=0;i<6;++i)if(!span(spans[i],bytes[i],align[i]))return fail(e,"Invalid CUDA top-k loan");
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA top-k loans");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_topk_validate(const lie_cuda_topk_args *a,lie_cuda_topk_sizes *out,lie_error *e) {
    return validate(a,4,out,e);
}
lie_status lie_cuda_topk_f64_validate(const lie_cuda_topk_args *a,lie_cuda_topk_sizes *out,lie_error *e) {
    return validate(a,8,out,e);
}
lie_status lie_cuda_topk_i64_validate(const lie_cuda_topk_args *a,lie_cuda_topk_sizes *out,lie_error *e) {
    return validate(a,8,out,e);
}
