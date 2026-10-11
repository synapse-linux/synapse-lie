/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/attention.py projection row assembly. */
#include "lie/cuda_qwen4exp_attention.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
constexpr uint32_t Q=12288,K=512,V=512,IQ=512,IK=128,WIDTH=Q+K+V+IQ+IK;

__global__ void pack_rows(const __nv_bfloat16 *q,const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,const __nv_bfloat16 *iq,const __nv_bfloat16 *ik,
    __nv_bfloat16 *out,uint32_t rows,const unsigned *upstream,bool guarded) {
    if(guarded&&*upstream)return;
    const uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(uint64_t)rows*WIDTH)return;
    const uint32_t row=(uint32_t)(i/WIDTH),col=(uint32_t)(i%WIDTH);
    if(col<Q)out[i]=q[(uint64_t)row*Q+col];
    else if(col<Q+K)out[i]=k[(uint64_t)row*K+col-Q];
    else if(col<Q+K+V)out[i]=v[(uint64_t)row*V+col-Q-K];
    else if(col<Q+K+V+IQ)out[i]=iq[(uint64_t)row*IQ+col-Q-K-V];
    else out[i]=ik[(uint64_t)row*IK+col-Q-K-V-IQ];
}
}

extern "C" lie_status lie_cuda_qwen4exp_attention_pack_enqueue(
    uint32_t rows,lie_cuda_span q,lie_cuda_span k,lie_cuda_span v,
    lie_cuda_span iq,lie_cuda_span ik,lie_cuda_span packed,
    lie_cuda_span upstream,void *stream,lie_error *e) {
    if(!rows||!q.data||!k.data||!v.data||!iq.data||!ik.data||!packed.data||!stream) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid Qwen4Exp attention projection pack request");
        return LIE_INVALID;
    }
    const uint64_t total=(uint64_t)rows*WIDTH;
    const uint32_t blocks=(uint32_t)((total+255u)/256u);
    pack_rows<<<blocks,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)q.data,(const __nv_bfloat16*)k.data,
        (const __nv_bfloat16*)v.data,(const __nv_bfloat16*)iq.data,
        (const __nv_bfloat16*)ik.data,(__nv_bfloat16*)packed.data,rows,
        (const unsigned*)upstream.data,upstream.data!=nullptr);
    const cudaError_t status=cudaGetLastError();
    if(status!=cudaSuccess) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Qwen4Exp attention projection pack launch failed: %s",cudaGetErrorString(status));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
