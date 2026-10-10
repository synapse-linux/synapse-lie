/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* PyTorch IndexKernel.cu at9186a08b2c12b534aa935ca92e3f94834939c06a.
 * Original128x4 elementwise body and opaque copy, selected contiguous vector
 * iterator offsets (out8, source0, index8). Uniform LIE guard is additive.
 * Raw upstream retained with its BSD3 notice under third_party/. */
#include "cuda_index_internal.h"
/* Original CUDA_KERNEL_ASSERT remains active in release builds. */
#ifdef NDEBUG
#define LIE_INDEX_RESTORE_NDEBUG
#undef NDEBUG
#endif
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#ifdef LIE_INDEX_RESTORE_NDEBUG
#define NDEBUG 1
#endif
namespace {
static constexpr int launch_bound2 = 4;
template<int nt,int vt,typename func_t>
__launch_bounds__(nt,launch_bound2)
__global__ void index_elementwise_kernel(const int64_t N,const func_t f) {
  const auto tid = threadIdx.x;
  const auto nv = nt * vt;
  auto idx = nv * blockIdx.x + tid;
  #pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}
template<int N>struct alignas(N) OpaqueType {char data[N];};
struct Index {
    lie_cuda_index_args a;
    __device__ void operator()(int idx)const {
        if(*(const unsigned *)a.guard.data)return;
        char *const out_data=(char *)a.output.data+(int64_t)idx*8;
        const char *const in_data=(const char *)a.input.data;
        int64_t index=*((const int64_t *)a.indices.data+idx);
        assert(-(int64_t)a.columns<=index && index<(int64_t)a.columns && "index out of bounds");
        if(index<0)index+=a.columns;
        const int64_t offset=index*8;
        using scalar_t=OpaqueType<8>;
        *(scalar_t*)out_data=*(scalar_t*)(in_data+offset);
    }
};
}
extern "C" lie_status lie_cuda_index_i64_launch(const lie_cuda_index_args *a,const lie_cuda_index_sizes *z,lie_error *e) {
    index_elementwise_kernel<128,4><<<z->grid_x,128,0,(cudaStream_t)a->stream>>>(z->elements,Index{*a});
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
