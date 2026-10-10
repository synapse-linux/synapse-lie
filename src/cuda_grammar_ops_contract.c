/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original Torch9186a08b2c iterator/dispatch selection; retained BSD3 notices. */
#include "lie/cuda_grammar_ops.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t at=(uintptr_t)s.data;if(!n)return !s.data && !s.bytes;
    return at && !(at%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && (x<=y?y-x<n:x-y<m);
}
static void collapse(int64_t *shape,int64_t strides[][2],uint32_t count,uint32_t rows,uint32_t cols,uint32_t *dims) {
    if(cols==1 || rows==1) {
        if(cols==1)for(uint32_t i=0;i<count;++i)strides[i][0]=strides[i][1];
    } else {for(uint32_t i=0;i<count;++i)if(strides[i][0]*cols!=strides[i][1])return;}
    *dims=1;shape[0]=(int64_t)rows*cols;shape[1]=0;for(uint32_t i=0;i<count;++i)strides[i][1]=0;
}
lie_status lie_cuda_grammar_point_plan(const lie_cuda_grammar_point_args *a,lie_cuda_grammar_point_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->op>LIE_GPOINT_MASK_BF16 || !a->rows || !a->columns)
        return fail(e,"Invalid original grammar pointwise ABI/shape");
    lie_cuda_grammar_point_sizes z={.op=a->op,.arity=1,.scalar_bytes={1,1,0},.kind=LIE_GPOINT_VECTOR,
        .dimensions=2,.block_threads=128,.thread_work=8,.vector_size=4,.elements=(uint64_t)a->rows*a->columns,.shape={a->columns,a->rows}};
    if(z.elements>INT32_MAX)return fail(e,"Original grammar iterator requires split64-bit element indexing");
    if(a->op==LIE_GPOINT_ARANGE_U8 || a->op==LIE_GPOINT_FILL_BOOL){z.arity=0;z.scalar_bytes[1]=0;}
    /* Original elems_per_thread<io_size==1>() is16, including bool fill.
     * Other vectorized grammar worklets have io_size>=2 and retain8. */
    if(a->op==LIE_GPOINT_FILL_BOOL)z.thread_work=16;
    if(a->op==LIE_GPOINT_SHIFT_U8){z.arity=2;z.scalar_bytes[2]=1;if(a->columns!=8 || a->input_row_stride || a->output_row_stride)return fail(e,"Original grammar shifts require eight broadcast columns");}
    if(a->op==LIE_GPOINT_COPY_BF16 || a->op==LIE_GPOINT_MASK_BF16)z.scalar_bytes[0]=z.scalar_bytes[1]=2;
    if(a->op==LIE_GPOINT_MASK_BF16){z.arity=2;z.scalar_bytes[2]=1;}
    if(a->op==LIE_GPOINT_ARANGE_U8 && (a->rows!=1 || a->columns!=8 || a->input_row_stride || a->output_row_stride))return fail(e,"Original grammar arange requires exactly eight shifts");
    if(a->input_row_stride && a->op!=LIE_GPOINT_CAST_BOOL && a->op!=LIE_GPOINT_COPY_BOOL && a->op!=LIE_GPOINT_COPY_BF16)
        return fail(e,"Unsupported original grammar input stride");
    if(a->output_row_stride && a->op!=LIE_GPOINT_COPY_BOOL && a->op!=LIE_GPOINT_COPY_BF16)return fail(e,"Unsupported original grammar output stride");
    for(uint32_t i=0;i<=z.arity;++i) {
        uint64_t row=(uint64_t)a->columns*z.scalar_bytes[i];
        if(i==0 && a->output_row_stride)row=a->output_row_stride;
        if(i==1 && a->input_row_stride)row=a->input_row_stride;
        if(row<(uint64_t)a->columns*z.scalar_bytes[i] || row>INT32_MAX)return fail(e,"Invalid original grammar rectangular stride");
        z.strides[i][0]=z.scalar_bytes[i];z.strides[i][1]=(int64_t)row;z.bytes[i]=(uint64_t)(a->rows-1)*row+(uint64_t)a->columns*z.scalar_bytes[i];
    }
    if(a->op==LIE_GPOINT_SHIFT_U8){z.strides[1][0]=0;z.strides[1][1]=1;z.bytes[1]=a->rows;
        z.strides[2][0]=1;z.strides[2][1]=0;z.bytes[2]=8;}
    collapse(z.shape,z.strides,z.arity+1,a->rows,a->columns,&z.dimensions);
    uint32_t contiguous=1;
    for(uint32_t i=0;i<=z.arity;++i){uint64_t offset=1;
        for(uint32_t d=0;d<z.dimensions;++d)offset+=(uint64_t)(z.shape[d]-1)*(uint64_t)z.strides[i][d];
        if(offset>INT32_MAX)return fail(e,"Original grammar iterator requires split64-bit byte offsets");
        if(z.elements>1 && (z.dimensions!=1 || z.strides[i][0]!=z.scalar_bytes[i]))contiguous=0;}
    if(a->op==LIE_GPOINT_CAST_BOOL){z.kind=contiguous?LIE_GPOINT_UNROLLED:LIE_GPOINT_CAST_LEGACY;z.thread_work=4;z.vector_size=1;}
    else if(!contiguous){z.kind=LIE_GPOINT_LEGACY;z.thread_work=4;z.vector_size=1;}
    else if(a->op==LIE_GPOINT_COPY_BOOL || a->op==LIE_GPOINT_COPY_BF16){z.kind=LIE_GPOINT_MEMCPY;z.block_threads=z.thread_work=z.vector_size=0;}
    else {
        const lie_cuda_span v[]={a->output,a->inputs[0],a->inputs[1]};
        for(uint32_t i=0;i<=z.arity;++i)while(z.vector_size>1 && (uintptr_t)v[i].data%(z.vector_size*z.scalar_bytes[i]))z.vector_size/=2;
        if(z.vector_size==1){z.kind=LIE_GPOINT_UNROLLED;z.thread_work=4;}
    }
    if(a->op==LIE_GPOINT_ARANGE_U8){z.kind=LIE_GPOINT_RANGE;z.block_threads=64;z.thread_work=z.vector_size=1;}
    if(z.kind!=LIE_GPOINT_MEMCPY)z.grid_x=(uint32_t)((z.elements+z.block_threads*z.thread_work-1)/(z.block_threads*z.thread_work));
    *out=z;return LIE_OK;
}
lie_status lie_cuda_grammar_point_validate(const lie_cuda_grammar_point_args *a,lie_cuda_grammar_point_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid original grammar pointwise queue");
    lie_cuda_grammar_point_sizes z;lie_status r=lie_cuda_grammar_point_plan(a,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_span v[]={a->output,a->inputs[0],a->inputs[1],a->guard};const uint64_t n[]={z.bytes[0],z.bytes[1],z.bytes[2],4};
    for(uint32_t i=0;i<4;++i)if(!span(v[i],n[i],i==3?4:z.scalar_bytes[i]))return fail(e,"Invalid original grammar pointwise loan");
    for(uint32_t i=1;i<4;++i)if(overlap(v[0],n[0],v[i],n[i]) && !(a->op==LIE_GPOINT_MASK_BF16 && i==1 && v[0].data==v[1].data && n[0]==n[1]))
        return fail(e,"Original grammar pointwise output aliases another loan");
    for(uint32_t i=1;i<3;++i)if(overlap(v[3],4,v[i],n[i]))return fail(e,"Original grammar pointwise guard aliases an input");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_grammar_index_plan(const lie_cuda_grammar_index_args *a,lie_cuda_grammar_index_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->put>1 || !a->source_rows || !a->rows || !a->columns || !a->max_grid_y)
        return fail(e,"Invalid original grammar advanced-index geometry");
    uint64_t elements=(uint64_t)a->rows*a->columns,rowbytes=(uint64_t)a->columns*2;
    if(elements>INT32_MAX || elements*2>(uint64_t)INT32_MAX+1 || (uint64_t)a->rows*8>INT32_MAX || rowbytes>INT32_MAX)
        return fail(e,"Original grammar advanced iterator requires split64-bit offsets");
    uint64_t matrix=(uint64_t)a->source_rows*rowbytes,compact=elements*2;
    lie_cuda_grammar_index_sizes z={.block_threads=128,.thread_work=4,.grid_x=(uint32_t)((elements+511)/512),.grid_y=1,
        .input_bytes=a->put?compact:matrix,.index_bytes=(uint64_t)a->rows*8,.output_bytes=a->put?matrix:compact};
    lie_cuda_gather_sizes *it=&z.iterator;it->rows=a->rows;it->source_columns=a->source_rows;it->columns=a->columns;
    it->dimensions=2;it->elements=elements;it->shape[0]=a->columns;it->shape[1]=a->rows;
    it->strides[0][0]=it->strides[1][0]=2;it->strides[0][1]=a->put?0:(int64_t)rowbytes;it->strides[1][1]=a->put?(int64_t)rowbytes:0;
    it->strides[2][0]=0;it->strides[2][1]=8;
    it->input_bytes=z.input_bytes;it->index_bytes=z.index_bytes;it->output_bytes=z.output_bytes;
    collapse(it->shape,it->strides,3,a->rows,a->columns,&it->dimensions);
    if(!a->put && it->dimensions==2 && !(rowbytes%16) && !((uintptr_t)a->input.data%16) && !((uintptr_t)a->output.data%16)) {
        z.vectorized=1;uint64_t threads=(rowbytes/16+31)/32*32;if(threads>256)threads=256;z.block_threads=(uint32_t)threads;
        z.thread_work=0;z.grid_x=a->rows;uint64_t y=(rowbytes+4095)/4096;if(y>a->max_grid_y)y=a->max_grid_y;z.grid_y=(uint32_t)y;
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_grammar_index_validate(const lie_cuda_grammar_index_args *a,lie_cuda_grammar_index_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid original grammar advanced-index queue");
    lie_cuda_grammar_index_sizes z;lie_status r=lie_cuda_grammar_index_plan(a,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_span v[]={a->input,a->indices,a->output,a->guard};const uint64_t n[]={z.input_bytes,z.index_bytes,z.output_bytes,4};
    const uint32_t align[]={2,8,2,4};for(uint32_t i=0;i<4;++i){if(!span(v[i],n[i],align[i]))return fail(e,"Invalid original grammar advanced-index loan");
        for(uint32_t j=0;j<i;++j)if(overlap(v[i],n[i],v[j],n[j]))return fail(e,"Original grammar advanced-index loans overlap");}
    *out=z;return LIE_OK;
}
