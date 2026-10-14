/* SPDX-License-Identifier: MIT */
/* Qwen4Exp Q8_0 HC decode fusion; preserves the BF16/F32 stage boundaries. */
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "hc_reduce.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {
using B=__nv_bfloat16;
constexpr uint32_t HIDDEN=2560u,STREAMS=4u,WIDE=HIDDEN*STREAMS;
constexpr uint32_t LOW=320u,PSS_CHUNKS=HIDDEN/256u,GROUPS=WIDE/32u;
constexpr uint32_t ROWS_PER_CTA=4u,Q8_BLOCK_BYTES=34u;

__device__ __forceinline__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float norm_weight(
    const lie_cuda_qwen4exp_tensor_view &v,uint64_t index) {
    if(v.type==LIE_GGUF_F32)return ((const float *)v.encoded.data)[index];
    if(v.type==LIE_GGUF_F16)return __half2float(((const __half *)v.encoded.data)[index]);
    if(v.type==LIE_GGUF_BF16)return __bfloat162float(((const B *)v.encoded.data)[index]);
    const uint8_t *block=(const uint8_t *)v.encoded.data+
        (index/32u)*Q8_BLOCK_BYTES;
    const float scale=__half2float(*reinterpret_cast<const __half *>(block));
    const int8_t q=((const int8_t *)(block+2u))[index%32u];
    return scale*(float)q;
}

template<bool HAS_INJECT>
__global__ void norm_down(lie_cuda_qwen4exp_hc_readout_args a) {
    const uint32_t lane=threadIdx.x&31u,warp=threadIdx.x>>5u;
    const uint32_t output=blockIdx.x*4u+warp;
    const uint32_t row0=blockIdx.y*ROWS_PER_CTA;
    constexpr uint32_t OUTPUTS=LOW+(HAS_INJECT?STREAMS:0u);
    __shared__ float inverse[ROWS_PER_CTA*STREAMS];
    if(threadIdx.x<ROWS_PER_CTA*STREAMS) {
        const uint32_t row=row0+threadIdx.x/STREAMS;
        const uint32_t stream=threadIdx.x%STREAMS;
        float total=0.f;
        if(row<a.rows) {
            for(uint32_t c=0;c<PSS_CHUNKS;++c)
                total=__fadd_rn(total,((const float *)a.pss.data)[
                    ((uint64_t)row*PSS_CHUNKS+c)*STREAMS+stream]);
            inverse[threadIdx.x]=lie_hc_reduction::inverse_rms(
                total,1.f/(float)HIDDEN,a.epsilon);
        } else inverse[threadIdx.x]=0.f;
    }
    __syncthreads();
    float accum[ROWS_PER_CTA]={};
    if(output<OUTPUTS) {
        const uint8_t *q8=output<LOW?
            (const uint8_t *)a.down.encoded.data+
                (uint64_t)output*GROUPS*Q8_BLOCK_BYTES:nullptr;
        const __half *inject=(const __half *)a.inject_weight.encoded.data;
        for(uint32_t group=0;group<GROUPS;++group) {
            const uint32_t column=group*32u+lane;
            const uint32_t stream=column/HIDDEN;
            const float gamma=norm_weight(a.norm,column);
            float weight=0.f;
            if(output<LOW) {
                const uint8_t *block=q8+(uint64_t)group*Q8_BLOCK_BYTES;
                const float scale=__half2float(*reinterpret_cast<const __half *>(block));
                weight=(float)((const int8_t *)(block+2u))[lane]*scale;
            } else if constexpr(HAS_INJECT) {
                weight=__half2float(inject[(uint64_t)(output-LOW)*WIDE+column]);
            }
            #pragma unroll
            for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
                const uint32_t row=row0+t;
                if(row<a.rows) {
                    const uint64_t at=(uint64_t)row*WIDE+column;
                    const B h=((const B *)a.h.data)[at];
                    const float normalized=__fmul_rn(__fmul_rn(
                        __bfloat162float(h),inverse[t*STREAMS+stream]),gamma);
                    const B rounded=__float2bfloat16_rn(normalized);
                    if(blockIdx.x==0u&&warp==0u)
                        ((B *)a.normed.data)[at]=rounded;
                    accum[t]=fmaf(__bfloat162float(rounded),weight,accum[t]);
                }
            }
        }
    }
    #pragma unroll
    for(uint32_t t=0;t<ROWS_PER_CTA;++t)
        for(int offset=16;offset;offset>>=1)
            accum[t]+=__shfl_down_sync(0xffffffffu,accum[t],offset);
    if(lane==0u&&output<OUTPUTS) {
        #pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
            const uint32_t row=row0+t;
            if(row<a.rows) {
                if(output<LOW)
                    ((float *)a.down_logits.data)[(uint64_t)row*LOW+output]=accum[t];
                else if constexpr(HAS_INJECT)
                    ((float *)a.inject_logits.data)[(uint64_t)row*STREAMS+output-LOW]=accum[t];
            }
        }
    }
}

__global__ void up_mix(lie_cuda_qwen4exp_hc_readout_args a) {
    const uint32_t lane=threadIdx.x&31u,stream=threadIdx.x>>5u;
    const uint32_t dim=blockIdx.x,row0=blockIdx.y*ROWS_PER_CTA;
    const uint32_t output=stream*HIDDEN+dim;
    const uint8_t *weights=(const uint8_t *)a.up.encoded.data+
        (uint64_t)output*(LOW/32u)*Q8_BLOCK_BYTES;
    float accum[ROWS_PER_CTA]={};
    for(uint32_t group=0;group<LOW/32u;++group) {
        const uint32_t column=group*32u+lane;
        const uint8_t *block=weights+(uint64_t)group*Q8_BLOCK_BYTES;
        const float scale=__half2float(*reinterpret_cast<const __half *>(block));
        const float weight=(float)((const int8_t *)(block+2u))[lane]*scale;
        #pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
            const uint32_t row=row0+t;
            if(row<a.rows) {
                const float x=__bfloat162float(((const B *)a.activations.data)[
                    (uint64_t)row*LOW+column]);
                accum[t]=fmaf(x,weight,accum[t]);
            }
        }
    }
    #pragma unroll
    for(uint32_t t=0;t<ROWS_PER_CTA;++t)
        for(int offset=16;offset;offset>>=1)
            accum[t]+=__shfl_down_sync(0xffffffffu,accum[t],offset);
    __shared__ float up[ROWS_PER_CTA][STREAMS];
    if(lane==0u) {
        #pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t)up[t][stream]=accum[t];
    }
    __syncthreads();
    if(threadIdx.x<ROWS_PER_CTA) {
        const uint32_t t=threadIdx.x,row=row0+t;
        if(row<a.rows) {
            float total=0.f;
            #pragma unroll
            for(uint32_t s=0;s<STREAMS;++s) {
                const float gate_input=bf(up[t][s]);
                const float gate=bf(1.f/(1.f+expf(-gate_input)));
                const float residual=__bfloat162float(((const B *)a.normed.data)[
                    (uint64_t)row*WIDE+(uint64_t)s*HIDDEN+dim]);
                const float product=bf(gate*residual);
                total=__fadd_rn(total,product);
            }
            ((B *)a.mixed.data)[(uint64_t)row*HIDDEN+dim]=
                __float2bfloat16_rn(__fdiv_rn(total,(float)STREAMS));
        }
    }
}

static lie_status backend(cudaError_t status,lie_error *e,const char *name) {
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s: %s",name,cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_hc_fused_norm_down(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    const dim3 grid((LOW+a->has_inject*STREAMS+3u)/4u,
                    (a->rows+ROWS_PER_CTA-1u)/ROWS_PER_CTA);
    if(a->has_inject)
        norm_down<true><<<grid,128,0,(cudaStream_t)a->stream>>>(*a);
    else norm_down<false><<<grid,128,0,(cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(),e,"Qwen4Exp fused HC norm/down enqueue failed");
}

extern "C" lie_status lie_cuda_qwen4exp_hc_fused_up_mix(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    const dim3 grid(HIDDEN,(a->rows+ROWS_PER_CTA-1u)/ROWS_PER_CTA);
    up_mix<<<grid,128,0,(cudaStream_t)a->stream>>>(*a);
    return backend(cudaGetLastError(),e,"Qwen4Exp fused HC up/mix enqueue failed");
}
