/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original CUDALoops numerical methods/worklets are generated without ATen.
 * BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "cuda_pointwise_internal.h"
#include "pointwise_pinned.cuh"
#include <cstdio>
namespace lie_pointwise_pinned {
template<class T>struct AddFunctor {
    T alpha;
    __device__ T operator()(T self,T other)const {
        return at::native::ufunc::add(self,other,alpha);
    }
};
inline c10::ScalarType output_type(uint32_t op) {
    if(op==LIE_POINT_BF16_F32 || op==LIE_POINT_I64_F32)return c10::ScalarType::Float;
    if(op==LIE_POINT_F64_I64 || op==LIE_POINT_ADD_I64_SCALAR || op==LIE_POINT_FILL_I64)return c10::ScalarType::Long;
    return c10::ScalarType::Double;
}
inline c10::ScalarType input_type(uint32_t op) {
    if(op==LIE_POINT_BF16_F32)return c10::ScalarType::BFloat16;
    if(op==LIE_POINT_F32_F64)return c10::ScalarType::Float;
    if(op==LIE_POINT_I64_F32 || op==LIE_POINT_ADD_I64_SCALAR)return c10::ScalarType::Long;
    return c10::ScalarType::Double;
}
template<class F>
cudaError_t launch_kernel(const lie_cuda_pointwise_args *a,const lie_cuda_pointwise_sizes *z,F f) {
    using namespace at::native;
    using traits=function_traits<F>;
    constexpr int inputs=traits::arity;
    std::array<char*,inputs+1> data={};data[0]=(char*)a->output.data;
    if constexpr(inputs>0)data[1]=(char*)a->input.data;
    if constexpr(inputs>1)data[2]=(char*)a->other.data;
    auto guard=(const uint32_t*)a->guard.data;auto queue=(cudaStream_t)a->stream;
    int count=(int)z->elements;
    if(z->kind==LIE_POINT_VECTOR) {
        vectorized_elementwise_kernel<2><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data);
    } else if(z->kind==LIE_POINT_UNROLLED) {
        TrivialOffsetCalculator<inputs> ic;TrivialOffsetCalculator<1> oc;
        if(z->needs_cast) {
            TensorIteratorBase types{inputs,{output_type(z->op),input_type(z->op),input_type(z->op)}};
            memory::LoadWithCast<inputs> loader(types);memory::StoreWithCast<1> storer(types);
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);
        } else {
            memory::LoadWithoutCast loader;memory::StoreWithoutCast storer;
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);
        }
    } else {
        if constexpr(inputs==2) {
            using arg0_t=typename traits::result_type;
            const int64_t *strides[]={z->strides[0],z->strides[1],z->strides[2]};
            OffsetCalculator<3> offset_calc((int)z->dimensions,z->shape,strides);
            auto loop=LIE_ORIGINAL_POINTWISE_LEGACY;
            elementwise_kernel<128,2><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,loop);
        } else return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}
#include "pointwise_worklets.cuh"
extern "C" lie_status lie_cuda_pointwise_launch(const lie_cuda_pointwise_args *a,
    const lie_cuda_pointwise_sizes *z,lie_error *e) {
    using namespace lie_pointwise_pinned;
    using namespace lie_pointwise_pinned::at::native;
    cudaError_t status=cudaErrorInvalidValue;
    switch(z->op) {
    case LIE_POINT_BF16_F32:case LIE_POINT_I64_F32:status=copy_original<float>(a,z);break;
    case LIE_POINT_F32_F64:status=copy_original<double>(a,z);break;
    case LIE_POINT_F64_I64:status=copy_original<int64_t>(a,z);break;
    case LIE_POINT_DIV_F64_SCALAR:case LIE_POINT_MUL_F64_SCALAR:
        status=launch_kernel(a,z,BUnaryFunctor<double,double,double,binary_internal::MulFunctor<double>>(binary_internal::MulFunctor<double>(),z->scalar));break;
    case LIE_POINT_SUB_F64_ROW:status=launch_kernel(a,z,AddFunctor<double>{-1.0});break;
    case LIE_POINT_EXP_F64:status=exp_original<double>(a,z);break;
    case LIE_POINT_FLOOR_F64:status=floor_original<double>(a,z);break;
    case LIE_POINT_ADD_I64_SCALAR:
        status=launch_kernel(a,z,BUnaryFunctor<int64_t,int64_t,int64_t,AddFunctor<int64_t>>(AddFunctor<int64_t>{1},z->integer));break;
    case LIE_POINT_FILL_I64:status=launch_kernel(a,z,FillFunctor<int64_t>(z->integer));break;
    case LIE_POINT_FILL_F64:status=launch_kernel(a,z,FillFunctor<double>(z->scalar));break;
    }
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
