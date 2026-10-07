/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c Indexing.cu index_select admission/control.
 * BSD3 notice: third_party/pytorch-9186a08b2c-logprobs/LICENSE. */
#include "lie/cuda_logprob_rows.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_logprob_rows_plan(const lie_cuda_logprob_rows_args *a,lie_cuda_logprob_rows_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->source_rows || a->source_rows>65535 ||
       !a->rows || a->rows>16 || !a->columns || !a->multiprocessors || a->multiprocessors>UINT32_MAX/8)
        return fail(e,"Unsupported original BF16 small-index-select shape or ABI");
    uint64_t source=(uint64_t)a->source_rows*a->columns,result=(uint64_t)a->rows*a->columns;
    if(source>=INT32_MAX || result>=INT32_MAX)return fail(e,"Original BF16 index-select requires32-bit tensor index math");
    uint32_t threads=a->columns<128?a->columns:128,blocks=(a->columns-1)/128+1,cap=a->multiprocessors*8;
    if(blocks>cap)blocks=cap;
    *out=(lie_cuda_logprob_rows_sizes){a->source_rows,a->rows,a->columns,a->multiprocessors,a->columns==1?1u:2u,threads,blocks,source*2,(uint64_t)a->rows*8,result*2};
    return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)s.data;return at && !(at%alignment) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
lie_status lie_cuda_logprob_rows_validate(const lie_cuda_logprob_rows_args *a,lie_cuda_logprob_rows_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid original BF16 index-select queue");
    lie_cuda_logprob_rows_sizes z;lie_status r=lie_cuda_logprob_rows_plan(a,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_span loans[]={a->input,a->indices,a->output,a->guard};const uint64_t bytes[]={z.input_bytes,z.index_bytes,z.output_bytes,4};
    const uint32_t alignments[]={2,8,2,4};
    for(uint32_t i=0;i<4;++i)if(!span(loans[i],bytes[i],alignments[i]))return fail(e,"Invalid original BF16 index-select loan");
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<=y?y-x<bytes[i]:x-y<bytes[j])return fail(e,"Overlapping original BF16 index-select loans");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_logprob_rows_gather_plan(const lie_cuda_logprob_rows_gather_args *a,lie_cuda_logprob_rows_gather_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->max_grid_y)
        return fail(e,"Invalid original selected-row gather ABI or startup grid limit");
    const lie_cuda_logprob_rows_args *s=&a->source;
    if(s->abi_version!=1 || s->struct_bytes!=sizeof(*s) || !s->source_rows || s->source_rows>65535 || !s->rows || s->rows>65535 || !s->columns)
        return fail(e,"Invalid original selected-row gather shape");
    uint64_t elements=(uint64_t)s->rows*s->columns,input=(uint64_t)s->source_rows*s->columns;
    if(s->rows<=16 && input<INT32_MAX && elements<INT32_MAX)
        return fail(e,"Original selected rows require SmallIndex rather than gather");
    if(elements>((uint64_t)INT32_MAX+1)/2 || (uint64_t)s->rows*8>INT32_MAX)
        return fail(e,"Original selected-row gather needs unsupported split64-bit iterator byte indexing");
    lie_cuda_logprob_rows_gather_sizes z={.grid_y=1,.input_bytes=input*2,.index_bytes=(uint64_t)s->rows*8,.output_bytes=elements*2};
    z.iterator=(lie_cuda_gather_sizes){.rows=s->rows,.source_columns=s->source_rows,.columns=s->columns,.dimensions=2,
        .block_threads=128,.thread_work=8,.grid_x=(uint32_t)((elements+1023)/1024),.elements=elements,
        .input_bytes=z.input_bytes,.index_bytes=z.index_bytes,.output_bytes=z.output_bytes,
        .shape={s->columns,s->rows},.strides={{2,(int64_t)s->columns*2},{2,0},{0,8}}};
    if(s->columns==1 || s->rows==1) {
        if(s->columns==1)for(uint32_t j=0;j<3;++j)z.iterator.strides[j][0]=z.iterator.strides[j][1];
        z.iterator.dimensions=1;z.iterator.shape[0]=(int64_t)elements;z.iterator.shape[1]=0;
        for(uint32_t j=0;j<3;++j)z.iterator.strides[j][1]=0;
    }
    z.block_threads=128;z.grid_x=z.iterator.grid_x;
    /* Exact fast_gather_kernel_eligible<16> metadata for contiguous BF16
     * source/result and index.view([rows,1]).expand([rows,columns]). */
    uint64_t row_bytes=(uint64_t)s->columns*2;
    if(z.iterator.dimensions==2 && !(row_bytes%16) && !((uintptr_t)s->input.data%16) && !((uintptr_t)s->output.data%16)) {
        z.kind=LIE_LROWS_GATHER_VECTORIZED;uint64_t threads=((row_bytes+15)/16+31)/32*32;
        z.block_threads=(uint32_t)(threads<256?threads:256);z.grid_x=s->rows;
        uint64_t y=(row_bytes+4095)/4096;z.grid_y=(uint32_t)(y<a->max_grid_y?y:a->max_grid_y);
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_logprob_rows_gather_validate(const lie_cuda_logprob_rows_gather_args *a,lie_cuda_logprob_rows_gather_sizes *out,lie_error *e) {
    if(!a || !out || !a->source.stream)return fail(e,"Invalid original selected-row gather queue");
    lie_cuda_logprob_rows_gather_sizes z;lie_status r=lie_cuda_logprob_rows_gather_plan(a,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_logprob_rows_args *s=&a->source;const lie_cuda_span loans[]={s->input,s->indices,s->output,s->guard};
    const uint64_t bytes[]={z.input_bytes,z.index_bytes,z.output_bytes,4};const uint32_t alignment[]={2,8,2,4};
    for(uint32_t i=0;i<4;++i)if(!span(loans[i],bytes[i],alignment[i]))return fail(e,"Invalid original selected-row gather loan");
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<=y?y-x<bytes[i]:x-y<bytes[j])return fail(e,"Overlapping original selected-row gather loans");
    }
    *out=z;return LIE_OK;
}
