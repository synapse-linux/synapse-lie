/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Reuses complete original SmallIndex/vectorized/generic numerical bodies
 * materialized at PyTorch9186a08b2c. BSD3 notices remain in their frozen source
 * capsules; no ATen runtime, replacement row kernel or numerical fusion. */
#include "lie/cuda_weight_select.h"
#include "logprob_gather_pinned.cuh"
#include "logprob_rows_pinned.cuh"
#include <cstdio>
namespace {
template<class T>void small(const lie_cuda_weight_select_args *a,const lie_cuda_weight_select_sizes *z) {
    using namespace lie_logprob_rows_pinned;using I=unsigned int;
    cuda::detail::TensorInfo<T,I> output={};cuda::detail::TensorInfo<const T,I> input={};
    cuda::detail::TensorInfo<const int64_t,I> indices={};
    output.data=(T*)a->output.data;input.data=(const T*)a->input.data;indices.data=(const int64_t*)a->indices.data;
    output.dims=input.dims=(int)z->dimensions;indices.dims=1;
    output.sizes[0]=input.sizes[0]=1;output.strides[0]=input.strides[0]=a->columns;
    if(z->dimensions==2) {output.sizes[1]=input.sizes[1]=a->columns;output.strides[1]=input.strides[1]=1;}
    indices.sizes[0]=a->rows;indices.strides[0]=1;const auto guard=(const uint32_t*)a->guard.data;
    if(z->dimensions==1)indexSelectSmallIndex<T,int64_t,I,1,1,-2><<<z->grid_x,z->block_threads,0,(cudaStream_t)a->stream>>>(
        guard,output,input,indices,0,0,a->columns,a->source_rows);
    else indexSelectSmallIndex<T,int64_t,I,2,2,-2><<<z->grid_x,z->block_threads,0,(cudaStream_t)a->stream>>>(
        guard,output,input,indices,0,0,a->columns,a->source_rows);
}
}
extern "C" lie_status lie_cuda_weight_select_enqueue(const lie_cuda_weight_select_args *a,lie_error *e) {
    lie_cuda_weight_select_sizes z;lie_status s=lie_cuda_weight_select_validate(a,&z,e);if(s!=LIE_OK)return s;
    cudaError_t code;
    if(z.kind==LIE_WSELECT_SMALL) {
        if(a->scalar_bytes==2)small<uint16_t>(a,&z);else small<uint32_t>(a,&z);code=cudaGetLastError();
    } else {
        using namespace lie_logprob_gather_pinned;TensorIterator iterator={&z.iterator};
        uint64_t row_bytes=(uint64_t)a->columns*a->scalar_bytes;
        bool fast=at::native::fast_gather_kernel_eligible<16>(iterator,(char*)a->output.data,(char*)a->input.data,
            (size_t)row_bytes,a->scalar_bytes);
        if(fast!=(z.kind==LIE_WSELECT_VECTORIZED)) {
            if(e)std::snprintf(e->message,sizeof(e->message),"Original CUDA weight gather eligibility differs from admitted metadata");return LIE_INVALID;
        }
        if(fast) {
            at::native::vectorized_gather_kernel<16,int64_t><<<dim3(z.grid_x,z.grid_y,1),z.block_threads,0,(cudaStream_t)a->stream>>>(
                (const uint32_t*)a->guard.data,(char*)a->output.data,(char*)a->input.data,(int64_t*)a->indices.data,
                (int)a->rows,(int64_t)row_bytes,a->source_rows,(int64_t)row_bytes,(int64_t)row_bytes,false);
            code=cudaGetLastError();
        } else {
            lie_cuda_gather_args args={};args.stream=a->stream;args.input=a->input;args.output=a->output;args.indices=a->indices;args.guard=a->guard;
            code=a->scalar_bytes==2?lie_gather_pinned::launch_original_indexed<2>(&args,&z.iterator,a->source_rows,a->columns):
                lie_gather_pinned::launch_original_indexed<4>(&args,&z.iterator,a->source_rows,a->columns);
        }
    }
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(code));return LIE_BACKEND_FAILED;
}
