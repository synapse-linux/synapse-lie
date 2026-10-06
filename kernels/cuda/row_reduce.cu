/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch F32 max/logsumexp stages. See reduce_pinned.cuh and the
 * BSD3 reference notice in third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "cuda_row_reduce_internal.h"
#include "reduce_launch.cuh"
#include <cstdio>
using namespace lie_reduce_pinned::at::native;
namespace {
template<class Ops,class Identity> void launch_reduce(const lie_cuda_row_reduce_args *a,
    const lie_cuda_row_reduce_sizes *z,const float *input,float *output,int64_t *indices,const Ops &ops,Identity identity) {
    auto scratch=(unsigned char *)a->scratch.data;
    lie_cuda_reduce_calculators calc={};
    /* Shape was already validated by the C17 enqueue owner. */
    lie_cuda_reduce_calculators_plan(a->rows,a->columns,4,4,&calc,nullptr);
    uint32_t shared=sizeof(Identity)==16?z->max_shared_bytes:z->scalar_shared_bytes;
    auto counters=z->semaphore_bytes?(int *)(scratch+z->semaphore_offset):nullptr;
    std::optional<char *> extra=indices?std::optional<char *>((char *)indices):std::nullopt;
    lie_reduce_launch::launch<float,float>(z->config,calc,input,output,extra,
        scratch+z->global_offset,counters,shared,a->stream,(const uint32_t *)a->guard.data,
        ops,identity,indices?2:1);
}
struct SumSubmit {
    const lie_cuda_row_reduce_args *args;
    const lie_cuda_row_reduce_sizes *sizes;
    const float *input;
    float *output;
    template<class Ops>void operator()(const Ops &ops)const {
        launch_reduce(args,sizes,input,output,nullptr,ops,0.0f);
    }
};
template<uint32_t Op> __global__ void pointwise(const float *input,float *amax,
    float *absolute,unsigned char *mask,float *exponent,float *lse,
    uint32_t count,uint32_t columns,const uint32_t *guard) {
    if(*guard)return;
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    if constexpr(Op==LIE_ROW_ABS)absolute[i]=fabsf(amax[i]);
    if constexpr(Op==LIE_ROW_EQUAL_INFINITY)mask[i]=absolute[i]==INFINITY;
    if constexpr(Op==LIE_ROW_MASK_INFINITY) {if(mask[i])amax[i]=0;}
    if constexpr(Op==LIE_ROW_SUBTRACT)exponent[i]=input[i]-amax[i/columns];
    if constexpr(Op==LIE_ROW_EXP)exponent[i]=std::exp(exponent[i]);
    if constexpr(Op==LIE_ROW_LOG)lse[i]=::log(lse[i]);
    if constexpr(Op==LIE_ROW_ADD)lse[i]=lse[i]+amax[i];
}
template<uint32_t Op> void launch_pointwise(const lie_cuda_row_reduce_args *a,
    const lie_cuda_row_reduce_sizes *z,uint32_t count) {
    auto scratch=(unsigned char *)a->scratch.data;
    pointwise<Op><<<(count+255)/256,256,0,(cudaStream_t)a->stream>>>(
        (const float *)a->input.data,(float *)(scratch+z->amax_offset),
        (float *)(scratch+z->abs_offset),scratch+z->mask_offset,
        (float *)(scratch+z->exp_offset),(float *)a->logsumexp.data,count,
        a->columns,(const uint32_t *)a->guard.data);
}
}
extern "C" lie_status lie_cuda_row_reduce_launch(uint32_t op,
    const lie_cuda_row_reduce_args *a,const lie_cuda_row_reduce_sizes *z,lie_error *e) {
    auto scratch=(unsigned char *)a->scratch.data;
    float *amax=(float *)(scratch+z->amax_offset),*exponent=(float *)(scratch+z->exp_offset);
    switch(op) {
    case LIE_ROW_MAX_INDEX:launch_reduce(a,z,(const float *)a->input.data,
        (float *)a->maximum.data,(int64_t *)a->first_index.data,MaxOps<float>{},thrust::pair<float,int64_t>(-INFINITY,0));break;
    case LIE_ROW_AMAX:launch_reduce(a,z,(const float *)a->input.data,amax,nullptr,func_wrapper<float>(MaxNanFunctor<float>{}),-INFINITY);break;
    case LIE_ROW_ABS:launch_pointwise<LIE_ROW_ABS>(a,z,a->rows);break;
    case LIE_ROW_EQUAL_INFINITY:launch_pointwise<LIE_ROW_EQUAL_INFINITY>(a,z,a->rows);break;
    case LIE_ROW_MASK_INFINITY:launch_pointwise<LIE_ROW_MASK_INFINITY>(a,z,a->rows);break;
    case LIE_ROW_SUBTRACT:launch_pointwise<LIE_ROW_SUBTRACT>(a,z,a->rows*a->columns);break;
    case LIE_ROW_EXP:launch_pointwise<LIE_ROW_EXP>(a,z,a->rows*a->columns);break;
    case LIE_ROW_SUM:with_original_sum_ops<float>(SumSubmit{a,z,exponent,(float *)a->logsumexp.data});break;
    case LIE_ROW_LOG:launch_pointwise<LIE_ROW_LOG>(a,z,a->rows);break;
    case LIE_ROW_ADD:launch_pointwise<LIE_ROW_ADD>(a,z,a->rows);break;
    default:if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA row-reduction stage");return LIE_INVALID;
    }
    cudaError_t status=cudaGetLastError();
    if(status!=cudaSuccess) {
        if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
