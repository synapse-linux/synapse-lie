// SPDX-License-Identifier: MIT
#include "cuda_head_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
__global__ void check(lie_cuda_head_args a) {
    if(*(const unsigned*)a.upstream_status.data) { if(!threadIdx.x)atomicOr((unsigned*)a.status.data,(unsigned)LIE_HEAD_UPSTREAM);return; }
    size_t i=(size_t)blockIdx.x*256+threadIdx.x;unsigned bits=0;
    if(i<(size_t)a.mixer.rows*a.mixer.dims && !isfinite(__bfloat162float(((const __nv_bfloat16*)a.mixer.buffers[LIE_HC_MIXED].data)[i])))bits|=LIE_HEAD_MIXED;
    if(i<(size_t)a.projection.m*a.projection.n && !isfinite(__bfloat162float(((const __nv_bfloat16*)a.projection.output.data)[i])))bits|=LIE_HEAD_LOGITS;
    if(bits)atomicOr((unsigned*)a.status.data,bits);
}
}
extern "C" lie_status lie_cuda_head_check(const lie_cuda_head_args *a,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->mixer.stream;cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);
    if(c==cudaSuccess) {
        size_t n=(size_t)a->mixer.rows*(a->mixer.dims>a->projection.n?a->mixer.dims:a->projection.n);
        check<<<(n+255)/256,256,0,stream>>>(*a);c=cudaGetLastError();
    }
    if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA head check failed: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED;
}
