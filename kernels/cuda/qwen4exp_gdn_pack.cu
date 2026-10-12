/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 Qwen4Exp GDN projection face assembly, adapted to the
 * original separate GGUF dense tensors. TensorFold source is MIT licensed. */
#include "lie/cuda_qwen4exp_gdn.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace {
constexpr unsigned kHidden = 2560;
constexpr unsigned kKeyHeads = 16;
constexpr unsigned kValueHeads = 48;
constexpr unsigned kHeadDim = 128;
constexpr unsigned kQkv = (2u * kKeyHeads + kValueHeads) * kHeadDim;
constexpr unsigned kGate = kValueHeads * kHeadDim;
constexpr unsigned kProjection = kQkv + kGate + 2u * kValueHeads;

template<bool Typed> __global__ void pack_projection(const __nv_bfloat16 *src,
                                __nv_bfloat16 *dst,unsigned rows) {
    const unsigned long long index=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long total=(unsigned long long)rows*kProjection;
    if(index>=total)return;
    const unsigned row=(unsigned)(index/kProjection);
    const unsigned col=(unsigned)(index%kProjection);
    if(Typed) {
        constexpr unsigned q8_width=kQkv+kGate,rate_width=2u*kValueHeads;
        const unsigned long long at=col<q8_width?
            (unsigned long long)row*q8_width+col:
            (unsigned long long)rows*q8_width+(unsigned long long)row*rate_width+col-q8_width;
        dst[index]=src[at];return;
    }
    const unsigned long long qkv_base=(unsigned long long)row*kQkv;
    const unsigned long long gate_base=(unsigned long long)rows*kQkv+(unsigned long long)row*kGate;
    const unsigned long long beta_base=(unsigned long long)rows*(kQkv+kGate)+(unsigned long long)row*kValueHeads;
    const unsigned long long alpha_base=(unsigned long long)rows*(kQkv+kGate+kValueHeads)+(unsigned long long)row*kValueHeads;
    if(col<kQkv)dst[index]=src[qkv_base+col];
    else if(col<kQkv+kGate)dst[index]=src[gate_base+col-kQkv];
    else if(col<kQkv+kGate+kValueHeads)dst[index]=src[beta_base+col-kQkv-kGate];
    else dst[index]=src[alpha_base+col-kQkv-kGate-kValueHeads];
}
}

template<bool Typed> static lie_status pack(uint32_t rows,
    lie_cuda_span projected,lie_cuda_span packed,void *stream,lie_error *e) {
    if(!rows || !projected.data || !packed.data || !stream) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid Qwen4Exp GDN projection pack request");
        return LIE_INVALID;
    }
    const unsigned long long total=(unsigned long long)rows*kProjection;
    const unsigned blocks=(unsigned)((total+255u)/256u);
    pack_projection<Typed><<<blocks,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16 *)projected.data,(__nv_bfloat16 *)packed.data,rows);
    const cudaError_t status=cudaGetLastError();
    if(status!=cudaSuccess) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Qwen4Exp GDN projection pack launch failed: %s",cudaGetErrorString(status));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
extern "C" lie_status lie_cuda_qwen4exp_gdn_pack_enqueue(uint32_t rows,
    lie_cuda_span projected,lie_cuda_span packed,void *stream,lie_error *e) {
    return pack<false>(rows,projected,packed,stream,e);
}
extern "C" lie_status lie_cuda_qwen4exp_gdn_pack_typed_enqueue(uint32_t rows,
    lie_cuda_span projected,lie_cuda_span packed,void *stream,lie_error *e) {
    return pack<true>(rows,projected,packed,stream,e);
}
