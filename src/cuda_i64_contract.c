/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch9186a08b2c RangeFactories/CUDALoops control. Original BSD3 notices
 * remain in third_party/pytorch-9186a08b2c-{logprobs,candidates}/LICENSE.
 * C17 metadata/span admission is LIE-owned. */
#include "lie/cuda_i64.h"
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_cuda_i64_plan(const lie_cuda_i64_args *a,lie_cuda_i64_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       a->op>LIE_CUDA_I64_ADD_SCALAR || !a->count || a->count>1048576 ||
       (a->op==LIE_CUDA_I64_ARANGE && a->scalar))
        return fail(e,"Invalid original CUDA I64 operation or shape");
    lie_cuda_i64_sizes z={.output_bytes=(uint64_t)a->count*8};
    if(a->op==LIE_CUDA_I64_ARANGE) {
        z.block_threads=64;z.thread_work=1;z.vector_size=1;
    } else {
        z.input_bytes=z.output_bytes;z.block_threads=128;z.thread_work=8;z.vector_size=2;
        if((uintptr_t)a->input.data%16 || (uintptr_t)a->output.data%16) {
            z.vector_size=1;z.thread_work=4;
        }
    }
    z.grid_x=(a->count+z.block_threads*z.thread_work-1)/(z.block_threads*z.thread_work);
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span a,uint64_t bytes,unsigned alignment) {
    if(!bytes)return !a.data && !a.bytes;
    uintptr_t p=(uintptr_t)a.data;return p && !(p%alignment) &&
        bytes<=a.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t bytes,lie_cuda_span b,uint64_t other) {
    uintptr_t p=(uintptr_t)a.data,q=(uintptr_t)b.data;
    return bytes && other && (p<=q?q-p<bytes:p-q<other);
}
lie_status lie_cuda_i64_validate(const lie_cuda_i64_args *a,lie_cuda_i64_sizes *out,lie_error *e) {
    lie_cuda_i64_sizes z;lie_status s=lie_cuda_i64_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->input,z.input_bytes,8) || !span(a->output,z.output_bytes,8) || !span(a->guard,4,4) ||
       overlap(a->input,z.input_bytes,a->output,z.output_bytes) || overlap(a->input,z.input_bytes,a->guard,4) ||
       overlap(a->output,z.output_bytes,a->guard,4))return fail(e,"Invalid original CUDA I64 span, guard or queue");
    *out=z;return LIE_OK;
}
