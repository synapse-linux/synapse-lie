/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original Torch9186a08b2c CUDALoops/TensorIterator admission/dispatch.
 * BSD3 notices in third_party/pytorch-9186a08b2c-{candidates,logprobs}/LICENSE. */
#include "lie/cuda_logprob_pointwise.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_logprob_pointwise_plan(const lie_cuda_logprob_pointwise_args *a,lie_cuda_logprob_pointwise_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->op>LIE_LPOINT_F8_E4M3_F32 || !a->rows || a->rows>65535 || !a->columns)
        return fail(e,"Invalid original raw-logprob pointwise ABI or shape");
    lie_cuda_logprob_pointwise_sizes z={.op=a->op,.rows=a->rows,.columns=a->columns,.arity=1,
        .scalar_bytes={8,8,0,0},.kind=LIE_LPOINT_VECTOR,.block_threads=128,.thread_work=8,.vector_size=2,
        .dimensions=2,.elements=(uint64_t)a->rows*a->columns,.shape={a->columns,a->rows}};
    if(z.elements>INT32_MAX)return fail(e,"Original raw-logprob iterator requires split64-bit indexing");
    if(a->op>=LIE_LPOINT_F16_F32) {
        const uint32_t widths[]={2,8,1,1,2,2,4,4,8,8,1,1};
        z.scalar_bytes[0]=4;z.scalar_bytes[1]=widths[a->op-LIE_LPOINT_F16_F32];z.needs_cast=1;
    }
    switch(a->op) {
    case LIE_LPOINT_BF16_F32:z.scalar_bytes[0]=4;z.scalar_bytes[1]=2;z.needs_cast=1;break;
    case LIE_LPOINT_I32_I64:z.scalar_bytes[1]=4;z.needs_cast=1;break;
    case LIE_LPOINT_F32_EQ_ZERO:z.scalar_bytes[0]=1;z.scalar_bytes[1]=4;break;
    case LIE_LPOINT_I64_LT_ZERO:z.scalar_bytes[0]=1;break;
    case LIE_LPOINT_WHERE_I64:z.arity=3;z.scalar_bytes[1]=1;z.scalar_bytes[2]=z.scalar_bytes[3]=8;break;
    case LIE_LPOINT_I64_OR_COLUMNS:z.arity=2;z.scalar_bytes[2]=8;break;
    case LIE_LPOINT_F32_SUB_ROWS:z.arity=2;z.scalar_bytes[0]=z.scalar_bytes[1]=z.scalar_bytes[2]=4;break;
    case LIE_LPOINT_FILL_ZERO_I64:case LIE_LPOINT_ARANGE_I64:z.arity=0;z.scalar_bytes[1]=0;break;
    default:break;
    }
    for(uint32_t i=0;i<3;++i) {
        uint32_t expected=LIE_LPOINT_CONTIGUOUS;
        if(a->op==LIE_LPOINT_I64_OR_COLUMNS && i==1)expected=LIE_LPOINT_COLUMNS;
        if(a->op==LIE_LPOINT_F32_SUB_ROWS && i==1)expected=LIE_LPOINT_ROWS;
        if(a->op==LIE_LPOINT_WHERE_I64 && i>0) {
            if(a->broadcast[i]!=LIE_LPOINT_CONTIGUOUS && a->broadcast[i]!=LIE_LPOINT_SCALAR)
                return fail(e,"Unsupported original raw-logprob WHERE broadcast");
            expected=a->broadcast[i];
        }
        if(a->broadcast[i]!=expected)return fail(e,"Invalid original raw-logprob operand broadcast");
    }
    z.bytes[0]=z.elements*z.scalar_bytes[0];z.strides[0][0]=z.scalar_bytes[0];z.strides[0][1]=(int64_t)a->columns*z.scalar_bytes[0];
    for(uint32_t i=1;i<=z.arity;++i) {
        uint32_t b=a->broadcast[i-1],s=z.scalar_bytes[i];uint64_t count=z.elements;
        z.strides[i][0]=s;z.strides[i][1]=(int64_t)a->columns*s;
        if(b==LIE_LPOINT_ROWS){count=a->rows;z.strides[i][0]=0;z.strides[i][1]=s;}
        else if(b==LIE_LPOINT_COLUMNS){count=a->columns;z.strides[i][1]=0;}
        else if(b==LIE_LPOINT_SCALAR){count=1;z.strides[i][0]=z.strides[i][1]=0;}
        z.bytes[i]=count*s;
    }
    if(a->columns==1 || a->rows==1) {
        if(a->columns==1)for(uint32_t i=0;i<=z.arity;++i)z.strides[i][0]=z.strides[i][1];
        z.dimensions=1;z.shape[0]=(int64_t)z.elements;z.shape[1]=0;
        for(uint32_t i=0;i<=z.arity;++i)z.strides[i][1]=0;
    } else {
        uint32_t coalesce=1;
        for(uint32_t i=0;i<=z.arity;++i)if(z.strides[i][0]*a->columns!=z.strides[i][1])coalesce=0;
        if(coalesce){z.dimensions=1;z.shape[0]=(int64_t)z.elements;z.shape[1]=0;for(uint32_t i=0;i<=z.arity;++i)z.strides[i][1]=0;}
    }
    for(uint32_t i=0;i<=z.arity;++i) {
        uint64_t offset=1;for(uint32_t d=0;d<z.dimensions;++d)offset+=(uint64_t)(z.shape[d]-1)*(uint64_t)z.strides[i][d];
        if(offset>INT32_MAX)return fail(e,"Original raw-logprob iterator requires split64-bit byte indexing");
        if(z.elements>1 && (z.dimensions!=1 || z.strides[i][0]!=z.scalar_bytes[i]))z.kind=LIE_LPOINT_LEGACY;
    }
    if(z.needs_cast){z.kind=LIE_LPOINT_UNROLLED;z.thread_work=4;z.vector_size=1;}
    else if(z.kind==LIE_LPOINT_LEGACY){z.thread_work=2;z.vector_size=1;}
    else {
        z.vector_size=16/z.scalar_bytes[0];if(z.vector_size>4)z.vector_size=4;
        const lie_cuda_span loans[]={a->output,a->inputs[0],a->inputs[1],a->inputs[2]};
        for(uint32_t i=0;i<=z.arity;++i)while(z.vector_size>1 && (uintptr_t)loans[i].data%(z.vector_size*z.scalar_bytes[i]))z.vector_size/=2;
        if(z.vector_size==1){z.kind=LIE_LPOINT_UNROLLED;z.thread_work=4;}
    }
    if(a->op==LIE_LPOINT_ARANGE_I64) {
        if(a->rows!=1)return fail(e,"Original raw-logprob arange requires one token-id vector");
        z.kind=LIE_LPOINT_RANGE;z.block_threads=64;z.thread_work=1;z.vector_size=1;
    }
    z.grid_x=(uint32_t)((z.elements+z.block_threads*z.thread_work-1)/(z.block_threads*z.thread_work));
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)s.data;if(!n)return !s.data && !s.bytes;
    return at && !(at%alignment) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && (x<=y?y-x<n:x-y<m);
}
lie_status lie_cuda_logprob_pointwise_validate(const lie_cuda_logprob_pointwise_args *a,lie_cuda_logprob_pointwise_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid raw-logprob pointwise queue");
    lie_cuda_logprob_pointwise_sizes z;lie_status r=lie_cuda_logprob_pointwise_plan(a,&z,e);if(r!=LIE_OK)return r;
    lie_cuda_span loans[]={a->output,a->inputs[0],a->inputs[1],a->inputs[2],a->guard};
    uint64_t bytes[]={z.bytes[0],z.bytes[1],z.bytes[2],z.bytes[3],4};
    for(uint32_t i=0;i<5;++i)if(!span(loans[i],bytes[i],i==4?4:z.scalar_bytes[i]))return fail(e,"Invalid raw-logprob pointwise loan");
    for(uint32_t i=1;i<5;++i)if(overlap(loans[0],bytes[0],loans[i],bytes[i]))return fail(e,"Raw-logprob output aliases another loan");
    for(uint32_t i=1;i<4;++i)if(overlap(loans[4],4,loans[i],bytes[i]))return fail(e,"Raw-logprob guard aliases an input");
    *out=z;return LIE_OK;
}
