// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared exact R161/R165 two-wave Q8 product/FMA/reduction body.
// Includer binds original AoS versus bit-identical planar weight loads.
// A private scale-transport instance retains original half bits, not new math.
#ifndef LIE_QWEN_Q8_K_PLANAR
#error "Bind LIE_QWEN_Q8_K_PLANAR explicitly to 0 or 1"
#endif

  constexpr int steps=10,producers=2,local_steps=steps/producers;
  constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
  static_assert(vdr==2 && QI8_0==8);
  constexpr int blocks=2560/QK8_0,blocks_per_iter=vdr*32/QI8_0;
#if LIE_QWEN_Q8_K_PLANAR
  const auto *row_codes=codes+static_cast<size_t>(blockIdx.x)*blocks*8;
  const auto *row_scales=scale_bits+static_cast<size_t>(blockIdx.x)*blocks;
#endif
  const int lane=threadIdx.x&31,wave=threadIdx.x>>5;
  const int kqs=vdr*(lane%(QI8_0/vdr));
#if defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) && LIE_QWEN_Q8_K_WEIGHT_BUFFER
#if LIE_QWEN_Q8_K_PLANAR
#error "The private weight-address axis retains original AoS storage"
#endif
  const auto weight_resource=Q8ArWeightResource(weights);
#endif
#if defined(LIE_QWEN_Q8_K_LOCAL_OWNER) && LIE_QWEN_Q8_K_LOCAL_OWNER
#if LIE_QWEN_Q8_K_PLANAR || (defined(LIE_QWEN_Q8_K_COMPACT_SCALES) && LIE_QWEN_Q8_K_COMPACT_SCALES) || (defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED) && LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED)
#error "Local-owner comparison is one native-AoS transport axis"
#endif
  // Wave0 keeps its own even groups; only wave1 crosses the CTA boundary.
  // Values remain rounded F32 products/scales, not a narrower representation.
  __shared__ float products[local_steps][32],scales[local_steps][32];
  float own_products[local_steps],own_scales[local_steps];
#else
  __shared__ float products[steps][32];
#if defined(LIE_QWEN_Q8_K_COMPACT_SCALES) && LIE_QWEN_Q8_K_COMPACT_SCALES
  static_assert(blocks_per_iter==8 && QI8_0/vdr==4 && sizeof(half)==2);
  __shared__ half scales[steps][blocks_per_iter];
#else
  __shared__ float scales[steps][32];
#endif
#endif
  int v[local_steps][vdr],u[local_steps][vdr];
  half dw[local_steps],dx[local_steps];
#pragma unroll
  for(int j=0;j<local_steps;++j){
    const int step=wave+j*producers;
    const int kb=lane/(QI8_0/vdr)+step*blocks_per_iter;
#if LIE_QWEN_Q8_K_PLANAR
    const auto *w_codes=row_codes+static_cast<uint32_t>(kb)*8U;
#elif defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) && LIE_QWEN_Q8_K_WEIGHT_BUFFER
    const uint32_t weight_offset=lie_q8_ar_weight_block_offset(blockIdx.x,lane,wave,j);
    const uint2 weight_codes=Q8ArWeightCodes(weight_resource,weight_offset+2U+4U*kqs);
#else
    const auto* w=weights+blockIdx.x*blocks+kb;
#endif
    const auto* x=input+kb;
#pragma unroll
    for(int i=0;i<vdr;++i){
#if LIE_QWEN_Q8_K_PLANAR
      v[j][i]=w_codes[kqs+i];
#elif defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) && LIE_QWEN_Q8_K_WEIGHT_BUFFER
      v[j][i]=__builtin_bit_cast(int,i==0?weight_codes.x:weight_codes.y);
#else
      v[j][i]=get_int_b2(w->qs,kqs+i);
#endif
      u[j][i]=get_int_b4(x->qs,kqs+i);
    }
#if LIE_QWEN_Q8_K_PLANAR
    dw[j]=__ushort_as_half(row_scales[static_cast<uint32_t>(kb)]);
#elif defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) && LIE_QWEN_Q8_K_WEIGHT_BUFFER
    dw[j]=__ushort_as_half(Q8ArWeightScale(weight_resource,weight_offset));
#else
    dw[j]=w->d;
#endif
    dx[j]=__low2half(x->ds);
  }
#pragma unroll
  for(int j=0;j<local_steps;++j){
    int dot=0;
#pragma unroll
    for(int i=0;i<vdr;++i)dot=ggml_hip_dp4a(v[j][i],u[j][i],dot);
#if defined(LIE_QWEN_Q8_K_LOCAL_OWNER) && LIE_QWEN_Q8_K_LOCAL_OWNER
    const float product=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));
    const float scale=__half2float(dx[j]);
    own_products[j]=product;own_scales[j]=scale;
#else
    const int step=wave+j*producers;
    products[step][lane]=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));
#if defined(LIE_QWEN_Q8_K_COMPACT_SCALES) && LIE_QWEN_Q8_K_COMPACT_SCALES
    // The four K8 consumers address the same original K32 input block.
    // One writer publishes its original half bits; all readers widen exactly.
#if !defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED) || !LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED
    if(kqs==0)scales[step][lane/(QI8_0/vdr)]=dx[j];
#endif
#else
    scales[step][lane]=__half2float(dx[j]);
#endif
#endif
  }
#if defined(LIE_QWEN_Q8_K_LOCAL_OWNER) && LIE_QWEN_Q8_K_LOCAL_OWNER
  // Publish only the peer wave under one uniform wave mask. Keeping the
  // register assignment unconditional avoids per-group register merges.
  if(wave!=0) {
#pragma unroll
    for(int j=0;j<local_steps;++j) {
      products[j][lane]=own_products[j];scales[j][lane]=own_scales[j];
    }
  }
#endif
#if defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED) && LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED
  // Products have no dependency on the scale publication. All five values
  // are already loaded; one lane mask covers their independent LDS stores.
  // The unchanged CTA barrier still precedes every consumer read.
  if(kqs==0) {
#pragma unroll
    for(int j=0;j<local_steps;++j) {
      const int step=wave+j*producers;
      scales[step][lane/(QI8_0/vdr)]=dx[j];
    }
  }
#endif
  __syncthreads();
  if(wave==0){
    float sum=0.0f;
#pragma unroll
    for(int step=0;step<steps;++step) {
#if defined(LIE_QWEN_Q8_K_LOCAL_OWNER) && LIE_QWEN_Q8_K_LOCAL_OWNER
      // Unrolled parity preserves the original even/odd ten-FMA sequence.
      if((step&1)==0)
        sum=Q8Materialize(__builtin_fmaf(own_products[step/2],own_scales[step/2],sum));
      else
        sum=Q8Materialize(__builtin_fmaf(products[step/2][lane],scales[step/2][lane],sum));
#elif defined(LIE_QWEN_Q8_K_COMPACT_SCALES) && LIE_QWEN_Q8_K_COMPACT_SCALES
      const float scale=Q8Materialize(__half2float(scales[step][lane/(QI8_0/vdr)]));
      sum=Q8Materialize(__builtin_fmaf(products[step][lane],scale,sum));
#else
      sum=Q8Materialize(__builtin_fmaf(products[step][lane],scales[step][lane],sum));
#endif
    }
    sum=native_q8::warp_reduce_sum<32>(sum);
#if defined(LIE_QWEN_Q8_SSM_CONV_EPILOGUE)
    if(lane==0){
#include "ssm_project_conv_c1_epilogue.inc"
    }
#else
    if(lane==0)output[blockIdx.x]=sum;
#endif
  }
