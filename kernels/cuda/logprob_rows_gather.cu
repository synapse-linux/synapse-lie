/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original numerical definitions in logprob_gather_pinned.cuh/gather_pinned.cuh.
 * BSD3 notices: retained candidates/index-gather capsules. C17 owns dispatch. */
#include "cuda_logprob_rows_internal.h"
#include "logprob_gather_pinned.cuh"
#include <cstdio>
extern "C" lie_status lie_cuda_logprob_rows_gather_launch(const lie_cuda_logprob_rows_gather_args *a,
    const lie_cuda_logprob_rows_gather_sizes *z,lie_error *e) {
    using namespace lie_logprob_gather_pinned;
    const lie_cuda_logprob_rows_args *s=&a->source;TensorIterator iterator={&z->iterator};
    bool fast=at::native::fast_gather_kernel_eligible<16>(iterator,(char *)s->output.data,(char *)s->input.data,(size_t)s->columns*2,2);
    if(fast!=(z->kind==LIE_LROWS_GATHER_VECTORIZED)) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Original selected-row gather eligibility differs from admitted C17 metadata");
        return LIE_INVALID;
    }
    cudaError_t r;
    if(fast) {
        at::native::vectorized_gather_kernel<16,int64_t><<<dim3(z->grid_x,z->grid_y,1),z->block_threads,0,(cudaStream_t)s->stream>>>(
            (const uint32_t *)s->guard.data,(char *)s->output.data,(char *)s->input.data,(int64_t *)s->indices.data,
            (int)s->rows,(int64_t)s->columns*2,s->source_rows,(int64_t)s->columns*2,(int64_t)s->columns*2,false);
        r=cudaGetLastError();
    } else {
        lie_cuda_gather_args args={};args.stream=s->stream;args.input=s->input;args.output=s->output;args.indices=s->indices;args.guard=s->guard;
        r=lie_gather_pinned::launch_original_indexed<2>(&args,&z->iterator,s->source_rows,s->columns);
    }
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
