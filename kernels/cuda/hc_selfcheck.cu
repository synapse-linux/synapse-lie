// SPDX-License-Identifier: MIT
#include "cuda_hc_selfcheck_internal.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void compare(const unsigned char *expected,const unsigned char *actual,uint64_t n,unsigned *status,unsigned bit) {
    for(uint64_t i=(uint64_t)blockIdx.x*256+threadIdx.x;i<n;i+=(uint64_t)gridDim.x*256)
        if(expected[i]!=actual[i])atomicOr(status,bit);
}
}
extern "C" lie_status lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t bytes[3],lie_cuda_span mismatch,void *stream,lie_error *e) {
    uintptr_t flag=(uintptr_t)mismatch.data;
    if(!stream || !flag || flag%4 || mismatch.bytes<4 || flag>UINTPTR_MAX-4)return LIE_INVALID;
    for(unsigned i=0;i<3;++i)if(bytes[i]) {
        uintptr_t a=(uintptr_t)expected[i].data,b=(uintptr_t)actual[i].data;uint64_t n=bytes[i];
        if(!a || !b || n>expected[i].bytes || n>actual[i].bytes || n>UINTPTR_MAX-a || n>UINTPTR_MAX-b ||
           (flag<a+n && a<flag+4) || (flag<b+n && b<flag+4))return LIE_INVALID;
    }
    for(unsigned i=0;i<3;++i)if(bytes[i]) {
        uint64_t blocks=(bytes[i]+255)/256;if(blocks>1024)blocks=1024;
        compare<<<(unsigned)blocks,256,0,(cudaStream_t)stream>>>((const unsigned char*)expected[i].data,(const unsigned char*)actual[i].data,bytes[i],(unsigned*)mismatch.data,1u<<i);
        cudaError_t c=cudaGetLastError();if(c!=cudaSuccess) {
            if(e)std::snprintf(e->message,sizeof(e->message),"CUDA HC byte comparison failed: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED;
        }
    }
    return LIE_OK;
}
