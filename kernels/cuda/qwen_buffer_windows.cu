// SPDX-License-Identifier: MIT
// Original arange(rows)[:,None] + arange(taps); DEVICE integer metadata only.
#include "cuda_qwen_buffers_internal.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void windows(int *out,size_t count,unsigned taps) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)out[i]=(int)(i/taps+i%taps);
}
}
extern "C" lie_status lie_cuda_qwen_buffer_windows_enqueue(lie_cuda_span out,uint32_t rows,uint32_t taps,void *stream,lie_error *e) {
    uint64_t count=(uint64_t)rows*taps;uintptr_t p=(uintptr_t)out.data;
    if(!rows || rows>65535 || !taps || taps>32 || !stream || !p || p%4 || count*4>out.bytes || count*4>UINTPTR_MAX-p) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid original prompt window index buffer");return LIE_INVALID;
    }
    windows<<<(count+255)/256,256,0,(cudaStream_t)stream>>>((int*)out.data,(size_t)count,taps);
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA window initialization failed: %s; drain shared queue",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
