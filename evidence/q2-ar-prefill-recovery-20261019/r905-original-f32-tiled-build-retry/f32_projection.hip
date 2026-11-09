// SPDX-License-Identifier: MIT
// Original F32 SIMT tiling, derived from the matrix multiplication contract.
// No imported numerical kernel or reduced-precision representation.
#include "lie/hip_qwen_f32_projection.h"
#include <hip/hip_runtime.h>
#include <cstddef>

namespace lie::qwen_hip::f32_projection {
namespace {
// Each thread owns a 2x2 output fragment. Transposed/padded weight LDS makes
// feature reads contiguous across lanes; the K32 stage is reused by all rows.
// All threads participate in both barriers, including the M513 tail block.
template<unsigned M>
__launch_bounds__(256) __global__ void F32StackTile32K32Kernel(
    const float* __restrict__ weights,const float* __restrict__ input,
    float* __restrict__ output) {
  constexpr unsigned K=2560;
  __shared__ float w_tile[32][33];
  __shared__ float x_tile[32][33];
  const unsigned tid=threadIdx.x;
  const unsigned load_row=tid/8,load_k=(tid%8)*4;
  const unsigned m0=blockIdx.x*32+(tid%16);
  const unsigned n0=blockIdx.y*32+(tid/16);
  float a00=0.0f,a01=0.0f,a10=0.0f,a11=0.0f;
  for(unsigned base=0;base<K;base+=32) {
    const unsigned wm=blockIdx.x*32+load_row;
    float4 w={0,0,0,0};
    if(wm<M)w=*reinterpret_cast<const float4*>(weights+std::size_t(wm)*K+base+load_k);
    const float4 x=*reinterpret_cast<const float4*>(
        input+std::size_t(blockIdx.y*32+load_row)*K+base+load_k);
    w_tile[load_k+0][load_row]=w.x;
    w_tile[load_k+1][load_row]=w.y;
    w_tile[load_k+2][load_row]=w.z;
    w_tile[load_k+3][load_row]=w.w;
    x_tile[load_row][load_k+0]=x.x;
    x_tile[load_row][load_k+1]=x.y;
    x_tile[load_row][load_k+2]=x.z;
    x_tile[load_row][load_k+3]=x.w;
    __syncthreads();
#pragma unroll
    for(unsigned kk=0;kk<32;++kk) {
      const float w0=w_tile[kk][tid%16];
      const float w1=w_tile[kk][tid%16+16];
      const float x0=x_tile[tid/16][kk];
      const float x1=x_tile[tid/16+16][kk];
      a00=__fmaf_rn(w0,x0,a00);
      a01=__fmaf_rn(w1,x0,a01);
      a10=__fmaf_rn(w0,x1,a10);
      a11=__fmaf_rn(w1,x1,a11);
    }
    // No shared stage is overwritten until every consumer has finished.
    __syncthreads();
  }
  if(m0<M) {
    output[std::size_t(n0)*M+m0]=a00;
    output[std::size_t(n0+16)*M+m0]=a10;
  }
  if(m0+16<M) {
    output[std::size_t(n0)*M+m0+16]=a01;
    output[std::size_t(n0+16)*M+m0+16]=a11;
  }
}
} // namespace
} // namespace lie::qwen_hip::f32_projection

extern "C" bool lie_hip_qwen_f32_stack_tiled(
    const lie_qwen_f32_projection_binding* binding,void* stream) {
  lie_qwen_f32_projection_plan plan;
  if(!lie_qwen_f32_projection_plan_make(binding,&plan))return false;
  using namespace lie::qwen_hip::f32_projection;
  const dim3 grid(plan.grid_x,plan.grid_y),threads(plan.threads);
  if(binding->m==96)
    hipLaunchKernelGGL((F32StackTile32K32Kernel<96>),grid,threads,0,
        static_cast<hipStream_t>(stream),binding->weights,binding->input,binding->output);
  else
    hipLaunchKernelGGL((F32StackTile32K32Kernel<513>),grid,threads,0,
        static_cast<hipStream_t>(stream),binding->weights,binding->input,binding->output);
  return hipGetLastError()==hipSuccess;
}
