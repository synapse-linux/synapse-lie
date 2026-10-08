/* SPDX-License-Identifier: MIT */
#include "lie/cuda_reduce.h"
#include "cuda_reduce_geometry.h"
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_reduce_plan(uint32_t op,uint32_t rows,uint32_t columns,
    const lie_cuda_row_reduce_device *device,lie_cuda_reduce_sizes *out,lie_error *e) {
    if(!out || op>LIE_CUDA_REDUCE_MEAN_F32 || (op==LIE_CUDA_REDUCE_ARGMAX_BF16 && columns==1))
        return fail(e,"Invalid or unported CUDA typed reduction");
    uint32_t mean=op==LIE_CUDA_REDUCE_MEAN_F32;
    lie_cuda_reduce_sizes z={0};z.op=op;z.scalar_bytes=op==LIE_CUDA_REDUCE_ARGMAX_BF16?2:mean?4:8;
    z.accumulator_bytes=mean?4:op==LIE_CUDA_REDUCE_SUM_I64?8:16;
    lie_cuda_reduce_geometry g;
    lie_status r=lie_cuda_reduce_geometry_plan(rows,columns,z.scalar_bytes,z.accumulator_bytes,device,&g,e);
    if(r!=LIE_OK)return r;
    z.config=g.config;z.shared_bytes=g.shared_bytes;z.global_bytes=g.global_bytes;z.semaphore_bytes=g.semaphore_bytes;
    lie_cuda_reduce_calculators calc;
    r=lie_cuda_reduce_calculators_plan(rows,columns,z.scalar_bytes,mean?4:8,&calc,e);
    if(r!=LIE_OK)return r;
    z.input_dims=calc.input_dims;z.output_dims=calc.output_dims;
    z.input_stride_bytes=calc.input_stride_bytes;z.output_stride_bytes=calc.output_stride_bytes;
    z.input_row_stride_bytes=calc.input_row_stride_bytes;
    z.input_bytes=(uint64_t)rows*columns*z.scalar_bytes;
    z.values_bytes=op==LIE_CUDA_REDUCE_ARGMAX_BF16?0:(uint64_t)rows*(mean?4:8);
    z.indices_bytes=(mean || op==LIE_CUDA_REDUCE_SUM_I64)?0:(uint64_t)rows*8;
    z.semaphore_offset=(g.global_bytes+15u)&~UINT64_C(15);
    z.scratch_bytes=(z.semaphore_offset+g.semaphore_bytes+15u)&~UINT64_C(15);
    *out=z;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    if(!n)return !s.data && !s.bytes;
    uintptr_t p=(uintptr_t)s.data;return p && p%align==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
lie_status lie_cuda_reduce_validate(const lie_cuda_reduce_args *a,lie_cuda_reduce_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_REDUCE_ABI || a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,"Invalid CUDA typed-reduction ABI or stream");
    lie_cuda_reduce_sizes z;lie_status r=lie_cuda_reduce_plan(a->op,a->rows,a->columns,&a->device,&z,e);
    if(r!=LIE_OK)return r;
    lie_cuda_span spans[]={a->input,a->values,a->indices,a->scratch,a->guard};
    uint64_t bytes[]={z.input_bytes,z.values_bytes,z.indices_bytes,z.scratch_bytes,4};
    /* Original ReduceOp aligns each input-vector slice's head itself. Only
     * output-vector loads require aligned whole base storage; scalar and
     * input-vector paths accept scalar-aligned sliced rows without a copy. */
    uint32_t align[]={z.scalar_bytes*z.config.output_vec_size,a->op==LIE_CUDA_REDUCE_MEAN_F32?4u:8u,8,16,4};
    for(uint32_t i=0;i<5;++i)if(!span(spans[i],bytes[i],align[i]))return fail(e,"Invalid CUDA typed-reduction loan");
    for(uint32_t i=0;i<5;++i)for(uint32_t j=i+1;j<5;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA typed-reduction loans");
    }
    *out=z;return LIE_OK;
}
