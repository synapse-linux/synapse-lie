/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch9186a08b2c Indexing.cu/ScatterGatherKernel.cu control, retained in
 * third_party/pytorch-9186a08b2c-{logprobs,index-gather,candidates}; BSD3 licenses
 * remain there. C17 metadata and byte-span admission are LIE-owned. */
#include "lie/cuda_weight_select.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_cuda_weight_select_plan(const lie_cuda_weight_select_args *a,lie_cuda_weight_select_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->source_rows || a->source_rows>1048576 ||
       !a->rows || a->rows>1048576 || !a->columns || a->columns>1048576 ||
       (a->scalar_bytes!=2 && a->scalar_bytes!=4) || !a->multiprocessors || a->multiprocessors>UINT32_MAX/8 || !a->max_grid_y)
        return fail(e,"Invalid original CUDA weight row selection shape");
    uint64_t input=(uint64_t)a->source_rows*a->columns,result=(uint64_t)a->rows*a->columns;
    lie_cuda_weight_select_sizes z={.input_bytes=input*a->scalar_bytes,.index_bytes=(uint64_t)a->rows*8,
        .output_bytes=result*a->scalar_bytes,.grid_y=1};
    if(a->rows<=16 && input<INT32_MAX && result<INT32_MAX) {
        z.kind=LIE_WSELECT_SMALL;z.dimensions=a->columns==1?1:2;
        z.block_threads=a->columns<128?a->columns:128;z.grid_x=(a->columns-1)/128+1;
        if(z.grid_x>a->multiprocessors*8)z.grid_x=a->multiprocessors*8;
    } else {
        if(z.output_bytes>(uint64_t)INT32_MAX || z.index_bytes>INT32_MAX)
            return fail(e,"Original CUDA weight row selection requires split64-bit iterator bytes");
        z.kind=LIE_WSELECT_GATHER;z.block_threads=128;z.grid_x=(uint32_t)((result+1023)/1024);
        z.iterator=(lie_cuda_gather_sizes){.dimensions=2,.block_threads=128,.thread_work=8,.grid_x=z.grid_x,
            .elements=result,.input_bytes=z.input_bytes,.index_bytes=z.index_bytes,.output_bytes=z.output_bytes,
            .shape={a->columns,a->rows},.strides={{a->scalar_bytes,(int64_t)a->columns*a->scalar_bytes},
                {a->scalar_bytes,0},{0,8}}};
        if(a->columns==1 || a->rows==1) {
            if(a->columns==1)for(unsigned i=0;i<3;++i)z.iterator.strides[i][0]=z.iterator.strides[i][1];
            z.iterator.dimensions=1;z.iterator.shape[0]=(int64_t)result;z.iterator.shape[1]=0;
            for(unsigned i=0;i<3;++i)z.iterator.strides[i][1]=0;
        }
        z.dimensions=z.iterator.dimensions;uint64_t row_bytes=(uint64_t)a->columns*a->scalar_bytes;
        if(z.dimensions==2 && !(row_bytes%16) && !((uintptr_t)a->input.data%16) && !((uintptr_t)a->output.data%16)) {
            z.kind=LIE_WSELECT_VECTORIZED;uint64_t threads=((row_bytes+15)/16+31)/32*32;
            z.block_threads=(uint32_t)(threads<256?threads:256);z.grid_x=a->rows;
            uint64_t y=(row_bytes+4095)/4096;z.grid_y=(uint32_t)(y<a->max_grid_y?y:a->max_grid_y);
        }
    }
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span a,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)a.data;return p && !(p%alignment) && bytes<=a.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
lie_status lie_cuda_weight_select_validate(const lie_cuda_weight_select_args *a,lie_cuda_weight_select_sizes *out,lie_error *e) {
    lie_cuda_weight_select_sizes z;lie_status s=lie_cuda_weight_select_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream)return fail(e,"Missing original CUDA weight selection stream");
    const lie_cuda_span buffers[]={a->input,a->indices,a->output,a->guard};
    const uint64_t bytes[]={z.input_bytes,z.index_bytes,z.output_bytes,4};
    const unsigned alignment[]={a->scalar_bytes,8,a->scalar_bytes,4};
    for(unsigned i=0;i<4;++i) {
        if(!span(buffers[i],bytes[i],alignment[i]))return fail(e,"Invalid original CUDA weight selection span");
        for(unsigned j=0;j<i;++j) {
            uintptr_t x=(uintptr_t)buffers[i].data,y=(uintptr_t)buffers[j].data;
            if(x<=y?y-x<bytes[i]:x-y<bytes[j])return fail(e,"Original CUDA weight selection spans overlap");
        }
    }
    *out=z;return LIE_OK;
}
