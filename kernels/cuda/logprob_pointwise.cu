/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c numerical methods/worklets, no ATen runtime.
 * BSD3 notices in the retained candidates/logprobs source capsules. */
#include "cuda_logprob_pointwise_internal.h"
#include "pointwise_pinned.cuh"
#include <cstdio>
namespace lie_pointwise_pinned {
template<class T>struct RawAddFunctor {
    T alpha;
    __device__ T operator()(T self,T other)const {return at::native::ufunc::add(self,other,alpha);}
};
inline c10::ScalarType raw_type(uint32_t op,uint32_t operand) {
    using c10::ScalarType;
    if(op>=LIE_LPOINT_F16_F32 && op<=LIE_LPOINT_F8_E4M3_F32) {
        constexpr ScalarType types[]={ScalarType::Half,ScalarType::Double,ScalarType::Byte,ScalarType::Char,
            ScalarType::UInt16,ScalarType::Short,ScalarType::UInt32,ScalarType::Int,ScalarType::UInt64,ScalarType::Long,ScalarType::Bool,
            ScalarType::Float8_e4m3fn};
        return operand?types[op-LIE_LPOINT_F16_F32]:ScalarType::Float;
    }
    if(op==LIE_LPOINT_BF16_F32)return operand?ScalarType::BFloat16:ScalarType::Float;
    if(op==LIE_LPOINT_I32_I64)return operand?ScalarType::Int:ScalarType::Long;
    if(op==LIE_LPOINT_F32_EQ_ZERO)return operand?ScalarType::Float:ScalarType::Bool;
    if(op==LIE_LPOINT_I64_LT_ZERO)return operand?ScalarType::Long:ScalarType::Bool;
    if(op==LIE_LPOINT_F32_SUB_ROWS)return ScalarType::Float;
    if(op==LIE_LPOINT_WHERE_I64 && operand==1)return ScalarType::Bool;
    return ScalarType::Long;
}
template<class F>
cudaError_t launch_raw(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z,F f) {
    using namespace at::native;using traits=function_traits<F>;
    constexpr int inputs=traits::arity;
    std::array<char*,inputs+1> data={};data[0]=(char *)a->output.data;
    for(int i=0;i<inputs;++i)data[i+1]=(char *)a->inputs[i].data;
    auto guard=(const uint32_t *)a->guard.data;auto queue=(cudaStream_t)a->stream;int count=(int)z->elements;
    if(z->kind==LIE_LPOINT_VECTOR) {
        if(z->vector_size==4)vectorized_elementwise_kernel<4><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data);
        else if(z->vector_size==2)vectorized_elementwise_kernel<2><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data);
        else return cudaErrorInvalidValue;
    } else if(z->kind==LIE_LPOINT_UNROLLED) {
        TrivialOffsetCalculator<inputs> ic;TrivialOffsetCalculator<1> oc;
        if(z->needs_cast) {
            TensorIteratorBase types{inputs,{raw_type(z->op,0),raw_type(z->op,1),raw_type(z->op,2),raw_type(z->op,3)}};
            memory::LoadWithCast<inputs> loader(types);memory::StoreWithCast<1> storer(types);
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);
        } else {
            memory::LoadWithoutCast loader;memory::StoreWithoutCast storer;
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);
        }
    } else if(z->kind==LIE_LPOINT_LEGACY) {
        using arg0_t=typename traits::result_type;
        const int64_t *strides[inputs+1];for(int i=0;i<=inputs;++i)strides[i]=z->strides[i];
        OffsetCalculator<inputs+1> offset_calc((int)z->dimensions,z->shape,strides);
        auto loop=LIE_ORIGINAL_POINTWISE_LEGACY;
        elementwise_kernel<128,2><<<z->grid_x,z->block_threads,0,queue>>>(guard,count,loop);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
}
#include "logprob_pointwise_pinned.cuh"
extern "C" lie_status lie_cuda_logprob_pointwise_launch(const lie_cuda_logprob_pointwise_args *a,
    const lie_cuda_logprob_pointwise_sizes *z,lie_error *e) {
    using namespace lie_pointwise_pinned;
    using namespace lie_pointwise_pinned::at::native;
    using namespace lie_pointwise_pinned::logprob;
    cudaError_t r=cudaErrorInvalidValue;
    switch(z->op) {
    case LIE_LPOINT_F16_F32:case LIE_LPOINT_F64_F32:case LIE_LPOINT_U8_F32:case LIE_LPOINT_I8_F32:
    case LIE_LPOINT_U16_F32:case LIE_LPOINT_I16_F32:case LIE_LPOINT_U32_F32:case LIE_LPOINT_I32_F32:
    case LIE_LPOINT_U64_F32:case LIE_LPOINT_I64_F32:case LIE_LPOINT_BOOL_F32:case LIE_LPOINT_F8_E4M3_F32:
    case LIE_LPOINT_BF16_F32:r=copy_original<float>(a,z);break;
    case LIE_LPOINT_I32_I64:r=copy_original<int64_t>(a,z);break;
    case LIE_LPOINT_F32_EQ_ZERO:r=launch_raw(a,z,AUnaryFunctor<float,float,bool,CompareEqFunctor<float>>(CompareEqFunctor<float>(EqOpType::EQ),0));break;
    case LIE_LPOINT_I64_LT_ZERO:r=less_zero_original<int64_t>(a,z);break;
    case LIE_LPOINT_I64_NOT:r=not_bits_original<int64_t>(a,z);break;
    case LIE_LPOINT_I64_XOR_SIGN:r=launch_raw(a,z,AUnaryFunctor<int64_t,int64_t,int64_t,BitwiseXorFunctor<int64_t>>(BitwiseXorFunctor<int64_t>(),INT64_C(0x80000000)));break;
    case LIE_LPOINT_WHERE_I64:r=where_original<uint64_t>(a,z);break;
    case LIE_LPOINT_I64_SUB_SIGN:r=launch_raw(a,z,BUnaryFunctor<int64_t,int64_t,int64_t,RawAddFunctor<int64_t>>(RawAddFunctor<int64_t>{-1},INT64_C(0x80000000)));break;
    case LIE_LPOINT_I64_REVERSE_IDS:r=launch_raw(a,z,AUnaryFunctor<int64_t,int64_t,int64_t,RawAddFunctor<int64_t>>(RawAddFunctor<int64_t>{-1},INT64_C(0xffffffff)));break;
    case LIE_LPOINT_I64_SHIFT32:r=shift_original<int64_t>(a,z);break;
    case LIE_LPOINT_I64_OR_COLUMNS:r=launch_raw(a,z,BinaryFunctor<int64_t,int64_t,int64_t,BitwiseOrFunctor<int64_t>>(BitwiseOrFunctor<int64_t>()));break;
    case LIE_LPOINT_F32_SUB_ROWS:r=launch_raw(a,z,BinaryFunctor<float,float,float,RawAddFunctor<float>>(RawAddFunctor<float>{-1}));break;
    case LIE_LPOINT_FILL_ZERO_I64:r=launch_raw(a,z,FillFunctor<int64_t>(0));break;
    case LIE_LPOINT_ARANGE_I64:r=range::arange_original(a,z);break;
    }
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
