// SPDX-License-Identifier: MIT
#include "lie/cuda_scalar.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
namespace {
__global__ void write_u32(uint32_t *at,uint32_t value) { *at=value; }
}
extern "C" lie_status lie_cuda_scalar_u32_enqueue(lie_cuda_span dst,uint32_t value,void *stream,lie_error *e) {
    if(!stream || !dst.data || dst.bytes<sizeof(uint32_t) ||
       (uintptr_t)dst.data%alignof(uint32_t)) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA scalar U32 destination or queue");
        return LIE_INVALID;
    }
    write_u32<<<1,1,0,(cudaStream_t)stream>>>((uint32_t*)dst.data,value);
    cudaError_t r=cudaGetLastError();
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
