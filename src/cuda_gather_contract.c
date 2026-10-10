/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch TensorIterator.cpp and ScatterGatherKernel.cu at9186a08b2c.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_gather.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static lie_status plan(uint32_t rows,uint32_t source_columns,uint32_t columns,uint32_t scalar,
    lie_cuda_gather_sizes *out,lie_error *e) {
    uint64_t input=(uint64_t)rows*source_columns;
    if(!out || !rows || rows>65535 || !source_columns || !columns || columns>source_columns ||
       input>((uint64_t)INT32_MAX+scalar-1u)/scalar || (uint64_t)rows*columns>((uint64_t)INT32_MAX+7u)/8u)
        return fail(e,"Invalid original contiguous gather shape or byte indexing");
    uint64_t elements=(uint64_t)rows*columns;
    lie_cuda_gather_sizes z={.rows=rows,.source_columns=source_columns,.columns=columns,
        .dimensions=2,.block_threads=128,.thread_work=8,.grid_x=(uint32_t)((elements+1023u)/1024u),
        .elements=elements,.input_bytes=input*scalar,.index_bytes=elements*8,.output_bytes=elements*scalar,
        .shape={columns,rows},.strides={{scalar,(int64_t)columns*scalar},{0,(int64_t)source_columns*scalar},{8,(int64_t)columns*8}}};
    /* Original reorder starts with columns,rows. Output stride8 is less than
     * columns*8; when columns=1 the equal-stride shape tie cannot swap1,rows.
     * Original coalesce merges singleton axes; a unit fastest axis adopts all
     * row strides. For two nonunit axes, the source zero stride prevents merge. */
    if(columns==1 || rows==1) {
        if(columns==1)for(uint32_t arg=0;arg<3;++arg)z.strides[arg][0]=z.strides[arg][1];
        z.dimensions=1;z.shape[0]=(int64_t)elements;z.shape[1]=0;
        for(uint32_t arg=0;arg<3;++arg)z.strides[arg][1]=0;
    }
    /* Original fast_gather requires a 2D iterator with index.stride[0]==0.
     * This index stride is8 for every admitted 2D shape, so it is ineligible. */
    for(uint32_t arg=0;arg<3;++arg) {
        uint64_t offset=1;
        for(uint32_t dim=0;dim<z.dimensions;++dim)
            offset+=(uint64_t)(z.shape[dim]-1)*(uint64_t)z.strides[arg][dim];
        if(offset>INT32_MAX)return fail(e,"Original I64 gather requires split64-bit iterator indexing");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_gather_i64_plan(uint32_t rows,uint32_t source,uint32_t columns,lie_cuda_gather_sizes *out,lie_error *e) {
    return plan(rows,source,columns,8,out,e);
}
lie_status lie_cuda_gather_bf16_plan(uint32_t rows,uint32_t source,uint32_t columns,lie_cuda_gather_sizes *out,lie_error *e) {
    return plan(rows,source,columns,2,out,e);
}
static int span(lie_cuda_span s,uint64_t bytes,uint32_t alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static lie_status validate(const lie_cuda_gather_args *a,uint32_t scalar,lie_cuda_gather_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,"Invalid CUDA gather ABI or stream");
    lie_cuda_gather_sizes z;
    lie_status r=plan(a->rows,a->source_columns,a->columns,scalar,&z,e);
    if(r!=LIE_OK)return r;
    lie_cuda_span loans[]={a->output,a->input,a->indices,a->guard};
    uint64_t bytes[]={z.output_bytes,z.input_bytes,z.index_bytes,4};
    const uint32_t alignments[]={scalar,scalar,8,4};
    for(uint32_t i=0;i<4;++i)if(!span(loans[i],bytes[i],alignments[i]))
        return fail(e,"Invalid CUDA gather loan");
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA gather loans");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_gather_i64_validate(const lie_cuda_gather_args *a,lie_cuda_gather_sizes *out,lie_error *e) {
    return validate(a,8,out,e);
}
lie_status lie_cuda_gather_bf16_validate(const lie_cuda_gather_args *a,lie_cuda_gather_sizes *out,lie_error *e) {
    return validate(a,2,out,e);
}
