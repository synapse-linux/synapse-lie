/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Typed launches for the complete original ReduceOp, retained in
 * reduce_pinned.cuh. All upstream types remain inside this numerical port. */
#include "cuda_reduce_internal.h"
#include "reduce_launch.cuh"
#include "reduce_mean_pinned.cuh"
#include <cuda_bf16.h>
#include <cstdio>
namespace {
using namespace lie_reduce_pinned::at::native;
template<class Input,class Output,class Ops,class Identity> void launch(
    const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,const Ops &ops,Identity identity,
    void *output,std::optional<char *> extra,int noutputs) {
    using R=ReduceOp<Input,Ops,uint32_t,Output>;
    static_assert(sizeof(typename R::arg_t)==4 || sizeof(typename R::arg_t)==8 || sizeof(typename R::arg_t)==16,"Original accumulator sizes");
    lie_cuda_reduce_calculators calc={z->input_dims,z->output_dims,z->input_stride_bytes,z->output_stride_bytes,z->input_row_stride_bytes};
    auto scratch=(unsigned char *)a->scratch.data;
    auto counters=z->semaphore_bytes?(int *)(scratch+z->semaphore_offset):nullptr;
    lie_reduce_launch::launch<Input,Output>(z->config,calc,(const Input *)a->input.data,(Output *)output,
        extra,a->scratch.data,counters,z->shared_bytes,a->stream,(const uint32_t *)a->guard.data,ops,identity,noutputs);
}
/* A namespace-scope callback keeps nvcc's extended-lambda parent template
 * independent of local closure types. Numerical sum lambda remains original. */
struct SumSubmit {
    const lie_cuda_reduce_args *args;
    const lie_cuda_reduce_sizes *sizes;
    template<class Ops>void operator()(const Ops &ops)const {
        launch<int64_t,int64_t>(args,sizes,ops,int64_t(0),args->values.data,std::nullopt,1);
    }
};
}
extern "C" lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *a,const lie_cuda_reduce_sizes *z,lie_error *e) {
    using namespace lie_reduce_pinned::at::native;
    static_assert(sizeof(__nv_bfloat16)==2 && alignof(__nv_bfloat16)==2,"Original BF16 storage");
    if(a->op==LIE_CUDA_REDUCE_ARGMAX_BF16) {
        using Pair=lie_reduce_pinned::at::native::detail::pair<float,int64_t>;
        static_assert(sizeof(Pair)==16,"Original Float/I64 argmax accumulator");
        launch<__nv_bfloat16,int64_t>(a,z,ArgMaxOps<float>{},Pair(-INFINITY,0),a->indices.data,std::nullopt,1);
    } else if(a->op==LIE_CUDA_REDUCE_MAX_F64) {
        using Pair=lie_reduce_pinned::at::native::detail::pair<double,int64_t>;
        static_assert(sizeof(Pair)==16,"Original F64/I64 maximum accumulator");
        launch<double,double>(a,z,MaxOps<double>{},Pair(-INFINITY,0),a->values.data,(char *)a->indices.data,2);
    } else if(a->op==LIE_CUDA_REDUCE_SUM_I64)
        with_original_sum_ops<int64_t>(SumSubmit{a,z});
    else if(a->op==LIE_CUDA_REDUCE_MEAN_F32) {
        // ReduceMomentKernel.cu mean_kernel_impl<float>: distinct F32 cast
        // has already happened; preserve F32 factor division and MeanOps.
        float factor=static_cast<float>(a->rows)/((uint64_t)a->rows*a->columns);
        launch<float,float>(a,z,MeanOps<float,float,float,float>{factor},float(0),a->values.data,std::nullopt,1);
    }
    else {if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA typed reduction");return LIE_INVALID;}
    cudaError_t status=cudaGetLastError();
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
