// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Private parallel output owners over the selected two-wave K transport.
// Each row retains its original products, ten FMAs and32-lane butterfly.
// Includer supplies vector_math/native_q8 from the unchanged vector module.
#include "../../../tools/qualification/q8-k-parallel-pairs-map.h"
namespace lie::qwen_hip::vector {
__launch_bounds__(128, 1) static __global__
void mul_mat_vec_q8_k_parallel_pairs(const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output) {
  constexpr int steps=10, local_steps=5;
  constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
  static_assert(vdr==2 && QI8_0==8);
  constexpr int blocks=2560/QK8_0;
  const auto owner=lie_q8_parallel_coordinate(threadIdx.x,0);
  __shared__ float products[2][steps][32];
  __shared__ float scales[steps][32];
  int v[local_steps][vdr],u[local_steps][vdr];
  half dw[local_steps],dx[local_steps];
#pragma unroll
  for(int j=0;j<local_steps;++j){
    const auto c=lie_q8_parallel_coordinate(threadIdx.x,j);
    const auto* w=weights+(blockIdx.x*2+c.row)*blocks+c.kb;
    const auto* x=input+c.kb;
#pragma unroll
    for(int i=0;i<vdr;++i){
      v[j][i]=get_int_b2(w->qs,c.kqs+i);
      u[j][i]=get_int_b4(x->qs,c.kqs+i);
    }
    dw[j]=w->d;
    if(owner.row==0)dx[j]=__low2half(x->ds);
  }
#pragma unroll
  for(int j=0;j<local_steps;++j){
    int dot=0;
#pragma unroll
    for(int i=0;i<vdr;++i)dot=ggml_hip_dp4a(v[j][i],u[j][i],dot);
    const auto c=lie_q8_parallel_coordinate(threadIdx.x,j);
    products[c.row][c.step][c.lane]=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));
    if(owner.row==0)scales[c.step][c.lane]=__half2float(dx[j]);
  }
  __syncthreads();
  if(owner.producer==0){
    float sum=0.0f;
#pragma unroll
    for(int step=0;step<steps;++step)
      sum=Q8Materialize(__builtin_fmaf(products[owner.row][step][owner.lane],scales[step][owner.lane],sum));
    sum=native_q8::warp_reduce_sum<32>(sum);
    if(owner.lane==0)output[blockIdx.x*2+owner.row]=sum;
  }
}
}  // namespace lie::qwen_hip::vector
