/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch9186a08b2c CUDALoops/MemoryAccess/TensorIterator/BinaryDivTrue control.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_pointwise.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_cuda_pointwise_plan(const lie_cuda_pointwise_args *a,lie_cuda_pointwise_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       a->op>LIE_POINT_FILL_F64 || !a->rows || a->rows>65535 || !a->columns)
        return fail(e,"Invalid original CUDA pointwise ABI or shape");
    lie_cuda_pointwise_sizes z={.op=a->op,.rows=a->rows,.columns=a->columns,.arity=1,
        .kind=LIE_POINT_VECTOR,.block_threads=128,.thread_work=8,.vector_size=2,.dimensions=1,
        .elements=(uint64_t)a->rows*a->columns,.input_scalar_bytes=8,.output_scalar_bytes=8,
        .scalar=a->scalar,.integer=a->integer};
    if(a->op==LIE_POINT_BF16_F32) {z.input_scalar_bytes=2;z.output_scalar_bytes=4;}
    else if(a->op==LIE_POINT_F32_F64)z.input_scalar_bytes=4;
    else if(a->op==LIE_POINT_I64_F32)z.output_scalar_bytes=4;
    else if(a->op==LIE_POINT_FILL_I64 || a->op==LIE_POINT_FILL_F64) {z.arity=0;z.input_scalar_bytes=0;}
    else if(a->op==LIE_POINT_SUB_F64_ROW)z.arity=2;
    if(z.elements>INT32_MAX)return fail(e,"Original CUDA pointwise requires split64-bit iterator indexing");
    z.input_bytes=z.elements*z.input_scalar_bytes;z.output_bytes=z.elements*z.output_scalar_bytes;
    z.other_bytes=z.arity==2?(uint64_t)a->rows*8:0;
    if(z.output_bytes-z.output_scalar_bytes+1u>INT32_MAX ||
       (z.input_bytes && z.input_bytes-z.input_scalar_bytes+1u>INT32_MAX))
        return fail(e,"Original CUDA pointwise requires split64-bit byte indexing");
    z.shape[0]=(int64_t)z.elements;z.strides[0][0]=z.output_scalar_bytes;z.strides[1][0]=z.input_scalar_bytes;
    if(a->op==LIE_POINT_BF16_F32 || a->op==LIE_POINT_F32_F64 ||
       a->op==LIE_POINT_F64_I64 || a->op==LIE_POINT_I64_F32) {
        z.kind=LIE_POINT_UNROLLED;z.thread_work=4;z.vector_size=1;z.needs_cast=1;
    } else {
        /* Original result-sized16-byte cap and actual alignment. These
         * F64/I64 operations never select the architecture-specific vec8. */
        uintptr_t alignment=(uintptr_t)a->output.data;
        if(z.arity)alignment|=(uintptr_t)a->input.data;
        if(z.arity==2)alignment|=(uintptr_t)a->other.data;
        if(alignment%16u) {z.kind=LIE_POINT_UNROLLED;z.thread_work=4;z.vector_size=1;}
    }
    if(z.arity==2) {
        z.strides[2][0]=8;
        if(a->columns>1) {
            z.kind=LIE_POINT_LEGACY;z.thread_work=2;z.vector_size=1;z.strides[2][0]=0;
            if(a->rows>1) {
                z.dimensions=2;z.shape[0]=a->columns;z.shape[1]=a->rows;
                z.strides[0][1]=z.strides[1][1]=(int64_t)a->columns*8;z.strides[2][1]=8;
            }
        }
        z.scalar=-1.0;
    } else if(a->op==LIE_POINT_DIV_F64_SCALAR) {
        if(!isfinite(a->scalar) || a->scalar==0.0)return fail(e,"Invalid original CUDA scalar reciprocal");
        /* Exact original high_prec_t(1.0)/CPU scalar_value<double>, not a
         * per-element division. This controls the final floor's mass bits. */
        z.scalar=1.0/a->scalar;
    }
    z.grid_x=(uint32_t)((z.elements+z.block_threads*z.thread_work-1u)/(z.block_threads*z.thread_work));
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    if(!n)return !s.data && !s.bytes;
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
lie_status lie_cuda_pointwise_validate(const lie_cuda_pointwise_args *a,lie_cuda_pointwise_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid CUDA pointwise stream");
    lie_cuda_pointwise_sizes z;lie_status r=lie_cuda_pointwise_plan(a,&z,e);if(r!=LIE_OK)return r;
    lie_cuda_span loans[]={a->output,a->input,a->other,a->guard};
    uint64_t bytes[]={z.output_bytes,z.input_bytes,z.other_bytes,4};
    uint32_t align[]={z.output_scalar_bytes,z.input_scalar_bytes,8,4};
    for(uint32_t i=0;i<4;++i)if(!span(loans[i],bytes[i],align[i]))return fail(e,"Invalid CUDA pointwise loan");
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA pointwise loans");
    }
    *out=z;return LIE_OK;
}
