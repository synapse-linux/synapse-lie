// SPDX-License-Identifier: MIT AND Apache-2.0
// DS4 31a4f814 ds4_qwen4_cuda.cuh::hc_combine / hc_norm_prefill maps
// contiguous hidden chunks to independent CTAs instead of serializing all
// streams in one CTA. Copyright (c) 2026 The ds4.c authors.
// Retain third_party/ds4-spark-top5/LICENSE. LIE adaptations: existing BF16
// residual boundaries, eleven ordered routed FMAs and TensorFold PSS order;
// retain third_party/tensorfold-v061-path/LICENSE and NOTICE.
#pragma once
#include "lie/cuda_qwen4exp_hc.h"
#include "lie/cuda_qwen4exp_hc_policy.h"
#include "lie/cuda_qwen4exp_hc_branch.h"
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "hc_reduce.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef LIE_DS4_HC_WRITEBACK_CANDIDATE
#define LIE_DS4_HC_WRITEBACK_CANDIDATE 0
#endif
namespace lie_ds4_hc_writeback {
using B=__nv_bfloat16;
constexpr unsigned E=2560,S=4,C=E/256;
inline bool selected(unsigned rows,lie_cuda_qmm_mode mode) {
    return lie_cuda_qwen4exp_hc_policy_selected(LIE_DS4_HC_WRITEBACK_CANDIDATE,rows,mode);
}

// One CTA owns one 256-column chunk and one residual stream. Four adjacent
// columns per lane retain the existing two-warp PSS sum bit for bit. No
// cross-CTA publication is consumed until the next same-stream kernel.
template<bool GROUPED,bool F32,class Args>
__global__ void combine(Args a) {
    if(*(const unsigned *)a.fault.data)return;
    const unsigned row=blockIdx.z,stream=blockIdx.y,chunk=blockIdx.x;
    const unsigned tid=threadIdx.x,lane=tid&31u,warp=tid/32u;
    const unsigned first=chunk*256u+tid*4u;
    const B gate=((const B *)a.inject.data)[(uint64_t)row*S+stream];
    float v[4];
    #pragma unroll
    for(unsigned j=0;j<4u;++j) {
        const unsigned d=first+j;
        B branch;
        if constexpr(GROUPED) {
            float sum=0.f;
            #pragma unroll
            for(unsigned route=0;route<11u;++route) {
                const uint64_t at=((uint64_t)row*11u+route)*E+d;
                const float x=F32?((const float *)a.expert_outputs.data)[at]:
                    __bfloat162float(((const B *)a.expert_outputs.data)[at]);
                sum=__fmaf_rn(x,((const float *)a.route_weights.data)[(uint64_t)row*11u+route],sum);
            }
            branch=__float2bfloat16_rn(sum);
        } else branch=((const B *)a.branch.data)[(uint64_t)row*E+d];
        const uint64_t at=((uint64_t)row*S+stream)*E+d;
        const B h=((const B *)a.h.data)[at];
        B y;
        if constexpr(GROUPED)y=__hfma(branch,gate,h);
        else {
            const B product=__float2bfloat16_rn(__bfloat162float(branch)*__bfloat162float(gate));
            y=__float2bfloat16_rn(__bfloat162float(h)+__bfloat162float(product));
        }
        ((B *)a.hout.data)[at]=y;v[j]=__bfloat162float(y);
    }
    float sum=__fmul_rn(v[1],v[1]);
    sum=__fmaf_rn(v[0],v[0],sum);sum=__fmaf_rn(v[2],v[2],sum);sum=__fmaf_rn(v[3],v[3],sum);
    for(unsigned off=16;off;off>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,off));
    __shared__ float partial[2];
    if(!lane)partial[warp]=sum;
    __syncthreads();
    if(!tid)((float *)a.pss.data)[((uint64_t)row*C+chunk)*S+stream]=__fadd_rn(partial[0],partial[1]);
}

__device__ __forceinline__ float gamma(const lie_cuda_qwen4exp_tensor_view &v,uint64_t i) {
    if(v.type==LIE_GGUF_F32)return ((const float *)v.encoded.data)[i];
    if(v.type==LIE_GGUF_F16)return __half2float(((const __half *)v.encoded.data)[i]);
    if(v.type==LIE_GGUF_BF16)return __bfloat162float(((const B *)v.encoded.data)[i]);
    const uint8_t *p=(const uint8_t *)v.encoded.data+(i/32u)*34u;
    return __half2float(*(const __half *)p)*(float)((const int8_t *)(p+2))[i%32u];
}
static __global__ void norm(lie_cuda_qwen4exp_hc_readout_args a,const unsigned *fault) {
    if(*fault)return;
    const unsigned row=blockIdx.z,stream=blockIdx.y,chunk=blockIdx.x,tid=threadIdx.x;
    __shared__ float inverse;
    if(!tid) {
        float total=0.f;
        for(unsigned c=0;c<C;++c)total=__fadd_rn(total,
            ((const float *)a.pss.data)[((uint64_t)row*C+c)*S+stream]);
        inverse=lie_hc_reduction::inverse_rms(total,1.f/(float)E,a.epsilon);
    }
    __syncthreads();
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        const uint64_t column=(uint64_t)stream*E+chunk*256u+tid*4u+j;
        const uint64_t at=(uint64_t)row*S*E+column;
        ((B *)a.normed.data)[at]=__float2bfloat16_rn(__fmul_rn(__fmul_rn(
            __bfloat162float(((const B *)a.h.data)[at]),inverse),gamma(a.norm,column)));
    }
}
}
