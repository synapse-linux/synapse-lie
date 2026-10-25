// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Private two-output instance of the selected R161/R165 Q8 K-cooperative
// algorithm. Includer supplies vector_math and native_q8 from vector.hip.
// Both rows retain the original rounded K8 products, ten-step lane FMA chain
// and32lane butterfly. Only the encoded input/scales and CTA are shared.
namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_row_pairs(const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input,float* __restrict__ output) {
  constexpr int steps=10,producers=2,local_steps=steps/producers,rows=2;
  constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
  static_assert(vdr==2&&QI8_0==8);
  constexpr int blocks=2560/QK8_0,blocks_per_iter=vdr*32/QI8_0;
  const int lane=threadIdx.x&31,wave=threadIdx.x>>5;
  const int kqs=vdr*(lane%(QI8_0/vdr));
  __shared__ float products[rows][steps][32];
  __shared__ float scales[steps][32];
  int v[rows][local_steps][vdr],u[local_steps][vdr];
  half dw[rows][local_steps],dx[local_steps];
#pragma unroll
  for(int j=0;j<local_steps;++j){
    const int step=wave+j*producers;
    const int kb=lane/(QI8_0/vdr)+step*blocks_per_iter;
    const auto* x=input+kb;
#pragma unroll
    for(int i=0;i<vdr;++i)u[j][i]=get_int_b4(x->qs,kqs+i);
    dx[j]=__low2half(x->ds);
#pragma unroll
    for(int r=0;r<rows;++r){
      const auto* w=weights+(blockIdx.x*rows+r)*blocks+kb;
#pragma unroll
      for(int i=0;i<vdr;++i)v[r][j][i]=get_int_b2(w->qs,kqs+i);
      dw[r][j]=w->d;
    }
  }
#pragma unroll
  for(int j=0;j<local_steps;++j){
    const int step=wave+j*producers;
    scales[step][lane]=__half2float(dx[j]);
#pragma unroll
    for(int r=0;r<rows;++r){
      int dot=0;
#pragma unroll
      for(int i=0;i<vdr;++i)dot=ggml_hip_dp4a(v[r][j][i],u[j][i],dot);
      products[r][step][lane]=Q8Materialize(__half2float(dw[r][j])*static_cast<float>(dot));
    }
  }
  __syncthreads();
  if(wave==0){
    float sum[rows]={};
#pragma unroll
    for(int step=0;step<steps;++step){
      const float scale=scales[step][lane];
#pragma unroll
      for(int r=0;r<rows;++r)
        sum[r]=Q8Materialize(__builtin_fmaf(products[r][step][lane],scale,sum[r]));
    }
#pragma unroll
    for(int r=0;r<rows;++r){
      const float value=native_q8::warp_reduce_sum<32>(sum[r]);
      if(lane==0)output[blockIdx.x*rows+r]=value;
    }
  }
}
}  // namespace lie::qwen_hip::vector
