/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Complete original NVIDIA RangeFactories kernel and original CUDALoops/add
 * numerical bodies at PyTorch9186a08b2c. BSD3 notices are retained in the
 * logprobs/candidates source capsules. Added uniform guard and LIE bindings;
 * no ATen runtime, new numerical algorithm or fused channel construction. */
#include "lie/cuda_i64.h"
#include "pointwise_pinned.cuh"
#include <cstdio>
namespace lie_i64_pinned {
using lie_pointwise_pinned::function_traits;
constexpr int num_threads() {return C10_WARP_SIZE*2;}
constexpr int thread_work_size=1;
constexpr int block_work_size=thread_work_size*num_threads();
template<typename index_t,typename func_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void elementwise_kernel_with_index(const uint32_t *lie_guard,index_t N,func_t f,
    typename function_traits<func_t>::result_type *data) {
  if(*lie_guard)return;
  #pragma unroll
  for(int i=0;i<thread_work_size;i++) {
    index_t idx=block_work_size*blockIdx.x+num_threads()*i+threadIdx.x;
    if(idx<N)data[idx]=f(idx);
  }
}
template<class T>struct AddFunctor {
    T alpha;
    __device__ T operator()(T self,T other)const {
        return lie_pointwise_pinned::at::native::ufunc::add(self,other,alpha);
    }
};
}
extern "C" lie_status lie_cuda_i64_enqueue(const lie_cuda_i64_args *a,lie_error *e) {
    lie_cuda_i64_sizes z;lie_status s=lie_cuda_i64_validate(a,&z,e);if(s!=LIE_OK)return s;
    auto guard=(const uint32_t*)a->guard.data;auto queue=(cudaStream_t)a->stream;
    if(a->op==LIE_CUDA_I64_ARANGE) {
        using scalar_t=int64_t;using accscalar_t=int64_t;
        const accscalar_t xstart=0,xstep=1;
        auto f=[xstart,xstep]GPU_LAMBDA(int64_t ind)->scalar_t {
            accscalar_t inc=xstep*static_cast<accscalar_t>(ind);
            accscalar_t val=xstart+inc;
            return static_cast<scalar_t>(val);
        };
        lie_i64_pinned::elementwise_kernel_with_index<int><<<z.grid_x,z.block_threads,0,queue>>>(
            guard,(int)a->count,f,(int64_t*)a->output.data);
    } else {
        using namespace lie_pointwise_pinned;using namespace at::native;
        AUnaryFunctor<int64_t,int64_t,int64_t,lie_i64_pinned::AddFunctor<int64_t>> f(
            lie_i64_pinned::AddFunctor<int64_t>{1},a->scalar);
        std::array<char*,2> data={(char*)a->output.data,(char*)a->input.data};
        if(z.vector_size==2)vectorized_elementwise_kernel<2><<<z.grid_x,z.block_threads,0,queue>>>(guard,(int)a->count,f,data);
        else {
            TrivialOffsetCalculator<1> ic,oc;memory::LoadWithoutCast loader;memory::StoreWithoutCast storer;
            unrolled_elementwise_kernel<decltype(f),decltype(data),4><<<z.grid_x,z.block_threads,0,queue>>>(
                guard,(int)a->count,f,data,ic,oc,loader,storer);
        }
    }
    cudaError_t code=cudaGetLastError();if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(code));return LIE_BACKEND_FAILED;
}
