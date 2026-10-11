// SPDX-License-Identifier: MIT
// Direct Antirez GGUF token lookup; source rows remain in their encoded format.
#include "lie/cuda_qwen4exp_embedding.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {
using B=__nv_bfloat16;

__device__ __forceinline__ float source_value(const lie_cuda_qwen4exp_embedding_args &a,
                                               uint32_t token,uint32_t dimension,
                                               uint32_t group,uint32_t lane) {
    const uint8_t *base=static_cast<const uint8_t*>(a.table.encoded.data);
    const uint64_t row_bytes=a.table.type==LIE_GGUF_Q8_0?
        (uint64_t)(a.hidden/32u)*34u:(uint64_t)a.hidden*
        (a.table.type==LIE_GGUF_F32?4u:2u);
    if(a.table.type==LIE_GGUF_Q8_0) {
        const uint8_t *block=base+(uint64_t)token*row_bytes+(uint64_t)group*34u;
        const float scale=__half2float(*reinterpret_cast<const __half*>(block));
        const int8_t q=reinterpret_cast<const int8_t*>(block+2u)[lane];
        return __fmul_rn(scale,(float)q);
    }
    const uint64_t index=(uint64_t)token*a.hidden+dimension;
    if(a.table.type==LIE_GGUF_F16)
        return __half2float(reinterpret_cast<const __half*>(base)[index]);
    if(a.table.type==LIE_GGUF_BF16)
        return __bfloat162float(reinterpret_cast<const B*>(base)[index]);
    return reinterpret_cast<const float*>(base)[index];
}

template<bool GUARDED> __global__ void lookup(lie_cuda_qwen4exp_embedding_args a) {
    const uint32_t lane=threadIdx.x,row=blockIdx.x,group=blockIdx.y;
    uint32_t *status=static_cast<uint32_t*>(a.status.data);
    if constexpr(GUARDED) {
        if(*static_cast<const uint32_t*>(a.upstream_status.data)) {
            if(!lane)atomicOr(status,(uint32_t)LIE_QWEN4EXP_EMBEDDING_UPSTREAM);
            return;
        }
    }
    int32_t token=lane?0:static_cast<const int32_t*>(a.ids.data)[row];
    token=__shfl_sync(0xffffffffu,token,0);
    if(token<0||(uint32_t)token>=a.vocabulary) {
        if(!lane)atomicOr(status,(uint32_t)LIE_QWEN4EXP_EMBEDDING_ID);
        return;
    }
    const uint32_t dimension=group*32u+lane;
    const float value=source_value(a,(uint32_t)token,dimension,group,lane);
    const B result=__float2bfloat16_rn(value);
    if(!isfinite(value)||!isfinite(__bfloat162float(result))) {
        if(!lane)atomicOr(status,(uint32_t)LIE_QWEN4EXP_EMBEDDING_NUMERIC);
        return;
    }
#pragma unroll
    for(uint32_t stream=0;stream<4u;++stream)
        static_cast<B*>(a.output.data)[((uint64_t)row*4u+stream)*a.hidden+dimension]=result;
}

lie_status backend(cudaError_t status,lie_error *e,const char *what) {
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s: %s",what,cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_embedding_enqueue(
    const lie_cuda_qwen4exp_embedding_args *a,lie_error *e) {
    lie_cuda_qwen4exp_embedding_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_embedding_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    cudaError_t result=cudaMemsetAsync(a->status.data,0,sizeof(uint32_t),stream);
    if(result!=cudaSuccess)return backend(result,e,"Qwen4Exp embedding status reset failed");
    const dim3 grid(a->rows,a->hidden/32u);
    if(a->upstream_status.data)
        lookup<true><<<grid,32,0,stream>>>(*a);
    else
        lookup<false><<<grid,32,0,stream>>>(*a);
    return backend(cudaGetLastError(),e,"Qwen4Exp embedding lookup enqueue failed");
}
