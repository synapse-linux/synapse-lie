/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original advanced BF16 index gather/scatter, negative indices preserved. */
#include "cuda_grammar_ops_internal.h"
#include "logprob_gather_pinned.cuh"
#include "grammar_index_pinned.cuh"
#include <cstdio>
namespace {
template<class F>cudaError_t generic(const lie_cuda_grammar_index_args *a,const lie_cuda_grammar_index_sizes *z,F f) {
    const auto num_indices=size_t{1};auto sizes=std::array<int64_t,25>{};auto strides=std::array<int64_t,25>{};auto index_ptrs=std::array<char*,25>{};
    sizes[0]=a->source_rows;strides[0]=(int64_t)a->columns*2;index_ptrs[0]=(char *)a->indices.data;
    char *const out_ptr=(char *)a->output.data;char *const in_ptr=(char *)a->input.data;
    const int64_t *iterator_strides[]={z->iterator.strides[0],z->iterator.strides[1],z->iterator.strides[2]};
    lie_gather_pinned::OffsetCalculator<3> offset_calc((int)z->iterator.dimensions,z->iterator.shape,iterator_strides);
    auto loop=LIE_ORIGINAL_GRAMMAR_INDEX_LOOP;
    lie_grammar_index_pinned::index_elementwise_kernel<128,4><<<z->grid_x,128,0,(cudaStream_t)a->stream>>>(
        (const uint32_t *)a->guard.data,(int64_t)z->iterator.elements,loop);
    return cudaGetLastError();
}
}
extern "C" lie_status lie_cuda_grammar_index_launch(const lie_cuda_grammar_index_args *a,const lie_cuda_grammar_index_sizes *z,lie_error *e) {
    using scalar_t=lie_grammar_index_pinned::OpaqueType<2>;cudaError_t r;
    if(!a->put){using namespace lie_logprob_gather_pinned;TensorIterator it={&z->iterator};
        bool fast=at::native::fast_gather_kernel_eligible<16>(it,(char *)a->output.data,(char *)a->input.data,(size_t)a->columns*2,2);
        if(fast!=(z->vectorized!=0)){if(e)std::snprintf(e->message,sizeof(e->message),"Original grammar gather eligibility differs from C17 metadata");return LIE_INVALID;}
        if(fast){at::native::vectorized_gather_kernel<16,int64_t><<<dim3(z->grid_x,z->grid_y,1),z->block_threads,0,(cudaStream_t)a->stream>>>(
            (const uint32_t *)a->guard.data,(char *)a->output.data,(char *)a->input.data,(int64_t *)a->indices.data,
            (int)a->rows,(int64_t)a->columns*2,a->source_rows,(int64_t)a->columns*2,(int64_t)a->columns*2,true);r=cudaGetLastError();}
        else {auto f=LIE_ORIGINAL_GRAMMAR_INDEX_GATHER;r=generic(a,z,f);}
    } else {auto f=LIE_ORIGINAL_GRAMMAR_INDEX_PUT;r=generic(a,z,f);}
    if(r==cudaSuccess)return LIE_OK;if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
