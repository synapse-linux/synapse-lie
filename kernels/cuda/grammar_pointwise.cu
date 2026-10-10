/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original separate grammar operators, C17 owns checked iterator/dispatch. */
#include "cuda_grammar_ops_internal.h"
#include "grammar_pointwise_base.cuh"
#include <cstdio>
namespace lie_grammar_pointwise_pinned {
inline cudaError_t cast_strided_original(const lie_cuda_grammar_point_args *,const lie_cuda_grammar_point_sizes *);
inline c10::ScalarType grammar_type(uint32_t op,uint32_t operand) {
    using c10::ScalarType;
    if(op==LIE_GPOINT_ARANGE_U8 || op==LIE_GPOINT_SHIFT_U8 || op==LIE_GPOINT_AND_U8)return ScalarType::Byte;
    if(op==LIE_GPOINT_CAST_BOOL)return operand?ScalarType::Byte:ScalarType::Bool;
    if(op==LIE_GPOINT_COPY_BF16)return ScalarType::BFloat16;
    if(op==LIE_GPOINT_MASK_BF16)return operand==2?ScalarType::Bool:ScalarType::BFloat16;
    return ScalarType::Bool;
}
template<class F>cudaError_t launch_grammar(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z,F f) {
    using namespace at::native;using traits=function_traits<F>;constexpr int inputs=traits::arity;
    std::array<char*,inputs+1> data={};data[0]=(char *)a->output.data;for(int i=0;i<inputs;++i)data[i+1]=(char *)a->inputs[i].data;
    auto queue=(cudaStream_t)a->stream;auto guard=(const uint32_t *)a->guard.data;int count=(int)z->elements;
    if(z->kind==LIE_GPOINT_VECTOR){
        if(z->vector_size==4)vectorized_elementwise_kernel<4><<<z->grid_x,128,0,queue>>>(guard,count,f,data);
        else if(z->vector_size==2)vectorized_elementwise_kernel<2><<<z->grid_x,128,0,queue>>>(guard,count,f,data);
        else return cudaErrorInvalidValue;
    } else if(z->kind==LIE_GPOINT_UNROLLED){
        TrivialOffsetCalculator<inputs> ic;TrivialOffsetCalculator<1> oc;
        if(z->op==LIE_GPOINT_CAST_BOOL){TensorIteratorBase types{inputs,{grammar_type(z->op,0),grammar_type(z->op,1),grammar_type(z->op,2),c10::ScalarType::Bool}};
            memory::LoadWithCast<inputs> loader(types);memory::StoreWithCast<1> storer(types);
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,128,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);
        } else {memory::LoadWithoutCast loader;memory::StoreWithoutCast storer;
            unrolled_elementwise_kernel<F,decltype(data),4><<<z->grid_x,128,0,queue>>>(guard,count,f,data,ic,oc,loader,storer);}
    } else if(z->kind==LIE_GPOINT_LEGACY){
        using arg0_t=typename traits::result_type;const int64_t *strides[inputs+1];for(int i=0;i<=inputs;++i)strides[i]=z->strides[i];
        OffsetCalculator<inputs+1> offset_calc((int)z->dimensions,z->shape,strides);
        auto loop=LIE_ORIGINAL_POINTWISE_LEGACY;elementwise_kernel<128,4><<<z->grid_x,128,0,queue>>>(guard,count,loop);
    } else if(z->kind==LIE_GPOINT_CAST_LEGACY){
        return cast_strided_original(a,z);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
}
#include "grammar_worklets_pinned.cuh"
namespace lie_grammar_pointwise_pinned {
inline cudaError_t cast_strided_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
    using namespace at::native;using scalar_t=bool;auto f=LIE_ORIGINAL_BOOL_COPY_WORKLET;using arg0_t=bool;
    std::array<char*,2> data={(char *)a->output.data,(char *)a->inputs[0].data};std::array<c10::ScalarType,2> dtypes={c10::ScalarType::Bool,c10::ScalarType::Byte};
    const int64_t *strides[]={z->strides[0],z->strides[1]};OffsetCalculator<2> offset_calc((int)z->dimensions,z->shape,strides);
    auto loop=LIE_ORIGINAL_GRAMMAR_CAST_LEGACY;
    elementwise_kernel<128,4><<<z->grid_x,128,0,(cudaStream_t)a->stream>>>((const uint32_t *)a->guard.data,(int)z->elements,loop);
    return cudaGetLastError();
}
}
extern "C" lie_status lie_cuda_grammar_point_launch(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z,lie_error *e) {
    using namespace lie_grammar_pointwise_pinned;using namespace lie_grammar_pointwise_pinned::at::native;using namespace lie_grammar_pointwise_pinned::grammar;
    cudaError_t r=cudaErrorInvalidValue;
    if(z->kind==LIE_GPOINT_MEMCPY)r=cudaMemcpyAsync(a->output.data,a->inputs[0].data,(size_t)z->elements*z->scalar_bytes[0],cudaMemcpyDeviceToDevice,(cudaStream_t)a->stream);
    else switch(z->op){
    case LIE_GPOINT_ARANGE_U8:r=range::shifts_original(a,z);break;
    case LIE_GPOINT_SHIFT_U8:r=shift_original(a,z);break;
    case LIE_GPOINT_AND_U8:r=and_original(a,z);break;
    case LIE_GPOINT_CAST_BOOL:r=z->kind==LIE_GPOINT_CAST_LEGACY?cast_strided_original(a,z):copy_bool_original(a,z);break;
    case LIE_GPOINT_COPY_BOOL:r=copy_bool_original(a,z);break;
    case LIE_GPOINT_FILL_BOOL:r=launch_grammar(a,z,FillFunctor<bool>(false));break;
    case LIE_GPOINT_NOT_BOOL:r=bool_not_original(a,z);break;
    case LIE_GPOINT_COPY_BF16:r=copy_bf16_original(a,z);break;
    case LIE_GPOINT_MASK_BF16:r=masked_fill_original(a,z);break;
    }
    if(r==cudaSuccess)return LIE_OK;if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
