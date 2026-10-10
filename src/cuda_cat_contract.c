/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c Shape.cu cat_out_cuda/parallel_cat dispatch.
 * BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "cuda_cat_internal.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static uint64_t consumed(const lie_cuda_cat_input *x,uint32_t scalar) {
    if(!x->rows || !x->columns)return 0;
    return (uint64_t)(x->row_broadcast?1:x->rows)*x->columns*scalar;
}
lie_status lie_cuda_cat_plan(const lie_cuda_cat_args *a,lie_cuda_cat_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
        (a->scalar_bytes!=2 && a->scalar_bytes!=4 && a->scalar_bytes!=8) || a->dimension>1 ||
        a->count<2 || a->count>65535 || !a->inputs || !a->multiprocessors || a->multiprocessors>65535)
        return fail(e,"Invalid original CUDA cat ABI, shape domain or device");
    lie_cuda_cat_sizes z={.count=a->count,.dimension=a->dimension,.scalar_bytes=a->scalar_bytes,.all_contiguous=1};
    uint32_t common=a->dimension?a->inputs[0].rows:a->inputs[0].columns;uint64_t total=0;
    for(uint32_t i=0;i<a->count;++i) {
        const lie_cuda_cat_input *x=&a->inputs[i];
        if(x->row_broadcast>1 || (a->dimension?x->rows:x->columns)!=common ||
            (uint64_t)x->rows*x->columns>=INT32_MAX)
            return fail(e,"Invalid original CUDA cat input shape or split64-bit indexing");
        total+=a->dimension?x->columns:x->rows;
        if(x->rows>1 && x->columns && x->row_broadcast)z.all_contiguous=0;
    }
    if(total>UINT32_MAX)return fail(e,"Original CUDA cat dimension overflow");
    z.rows=a->dimension?common:(uint32_t)total;z.columns=a->dimension?(uint32_t)total:common;
    z.elements=(uint64_t)z.rows*z.columns;
    if(z.elements>=INT32_MAX)return fail(e,"Original CUDA cat requires split64-bit indexing");
    z.output_bytes=z.elements*a->scalar_bytes;z.batch_size=z.all_contiguous?128:64;
    z.batches=z.elements?(a->count+z.batch_size-1)/z.batch_size:0;
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    if(!n)return !s.data && !s.bytes;
    uintptr_t p=(uintptr_t)s.data;return p && p%align==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t na,lie_cuda_span b,uint64_t nb) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return na && nb && x<y+nb && y<x+na;
}
lie_status lie_cuda_cat_validate(const lie_cuda_cat_args *a,lie_cuda_cat_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid original CUDA cat stream");
    lie_cuda_cat_sizes z;lie_status s=lie_cuda_cat_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!span(a->output,z.output_bytes,a->scalar_bytes) || !span(a->guard,4,4) || overlap(a->output,z.output_bytes,a->guard,4))
        return fail(e,"Invalid original CUDA cat output or guard loan");
    for(uint32_t i=0;i<a->count;++i) {
        const lie_cuda_cat_input *x=&a->inputs[i];uint64_t n=consumed(x,a->scalar_bytes);
        if(!span(x->data,n,a->scalar_bytes) || overlap(x->data,n,a->output,z.output_bytes) || overlap(x->data,n,a->guard,4))
            return fail(e,"Invalid or overlapping original CUDA cat input loan");
    }
    *out=z;return LIE_OK;
}
void lie_cuda_cat_cursor_init(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,lie_cuda_cat_cursor *c) {
    *c=(lie_cuda_cat_cursor){.aligned=1,.in_out_aligned=z->all_contiguous && (uintptr_t)a->output.data%16==0 &&
        (!a->dimension || (uint64_t)z->columns*a->scalar_bytes%16==0)};
}
int lie_cuda_cat_next_batch(const lie_cuda_cat_args *a,const lie_cuda_cat_sizes *z,lie_cuda_cat_cursor *c,lie_cuda_cat_batch *out) {
    if(c->first>=a->count || !z->elements)return 0;
    uint32_t count=a->count-c->first;if(count>z->batch_size)count=z->batch_size;
    lie_cuda_cat_batch b={.first=c->first,.count=count,.offset=c->offset,.dimensions=2,.grid_y=count,
        .output_shape={z->rows,z->columns},.output_stride={z->columns,1}};
    for(uint32_t i=0;i<count;++i) {
        const lie_cuda_cat_input *x=&a->inputs[c->first+i];uint32_t n=x->rows*x->columns;
        uint32_t dimension=n?(a->dimension?x->columns:x->rows):0;
        if(c->in_out_aligned) {
            uint64_t slice=a->dimension?x->columns:n;
            c->in_out_aligned=(slice*a->scalar_bytes)%16==0;
        }
        c->aligned&=(uintptr_t)x->data.data%16==0;
        c->in_out_aligned&=(uintptr_t)x->data.data%16==0;
        c->offset+=dimension;if(n>c->max_elements)c->max_elements=n;
    }
    b.max_elements=c->max_elements;
    if(c->in_out_aligned)b.kind=LIE_CAT_VECTOR;
    else if(z->all_contiguous && c->aligned)b.kind=LIE_CAT_ALIGNED;
    else b.kind=z->all_contiguous?LIE_CAT_CONTIGUOUS:LIE_CAT_STRIDED;
    if(b.kind<=LIE_CAT_ALIGNED) {
        uint32_t vec_bytes=b.kind==LIE_CAT_VECTOR || a->scalar_bytes>2?16:8;
        uint32_t work=vec_bytes/a->scalar_bytes;
        uint32_t threads=(c->max_elements+work-1)/work;
        b.block_x=128;b.grid_x=(threads+127)/128;
        if(b.grid_x>a->multiprocessors*32)b.grid_x=a->multiprocessors*32;
    } else {b.block_x=512;b.grid_x=a->multiprocessors*2;}
    if(b.kind==LIE_CAT_VECTOR) {
        uint32_t work=16/a->scalar_bytes;b.dimensions=a->dimension+1;
        b.output_shape[a->dimension]=(a->dimension?z->columns:(uint32_t)z->elements)/work;
        b.trailing_size=a->dimension?1:z->columns;b.output_stride[a->dimension]=1;
        if(a->dimension)b.output_stride[0]/=work;
    }
    c->first+=count;*out=b;return 1;
}
