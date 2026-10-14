/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original BF16 dtype and SmallIndex arithmetic; C17 owns geometry/submission.
 * BSD3 notices in the retained candidates/logprobs source capsules. */
#include "cuda_logprob_rows_internal.h"
#include "pointwise_pinned.cuh"
#include "logprob_rows_pinned.cuh"
#include <cstdio>
extern "C" lie_status lie_cuda_logprob_rows_launch(const lie_cuda_logprob_rows_args *a,
    const lie_cuda_logprob_rows_sizes *z,lie_error *e) {
    using namespace lie_logprob_rows_pinned;
    using BF16=lie_pointwise_pinned::c10::BFloat16;using I=unsigned int;
    cuda::detail::TensorInfo<BF16,I> output={};cuda::detail::TensorInfo<const BF16,I> input={};
    cuda::detail::TensorInfo<const int64_t,I> indices={};
    output.data=(BF16 *)a->output.data;input.data=(const BF16 *)a->input.data;indices.data=(const int64_t *)a->indices.data;
    output.dims=input.dims=(int)z->dimensions;indices.dims=1;
    output.sizes[0]=input.sizes[0]=1;output.strides[0]=input.strides[0]=z->columns;
    if(z->dimensions==2){output.sizes[1]=input.sizes[1]=z->columns;output.strides[1]=input.strides[1]=1;}
    indices.sizes[0]=z->rows;indices.strides[0]=1;
    auto queue=(cudaStream_t)a->stream;const auto guard=(const uint32_t *)a->guard.data;
    if(z->dimensions==1)indexSelectSmallIndex<BF16,int64_t,I,1,1,-2><<<z->grid_x,z->block_threads,0,queue>>>(guard,output,input,indices,0,0,z->columns,z->source_rows);
    else indexSelectSmallIndex<BF16,int64_t,I,2,2,-2><<<z->grid_x,z->block_threads,0,queue>>>(guard,output,input,indices,0,0,z->columns,z->source_rows);
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
