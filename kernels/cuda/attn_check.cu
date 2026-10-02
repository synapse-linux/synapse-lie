// SPDX-License-Identifier: MIT
#include "cuda_attn_internal.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void check(lie_cuda_attn_block_args a,size_t n) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned flag=0;
    if (i==0) {
        if (*(const unsigned*)a.prep.status.data) flag|=LIE_ATTN_BLOCK_PREP;
        if (*(const unsigned*)a.index.pool_status.data) flag|=LIE_ATTN_BLOCK_INDEX;
        if (*(const unsigned*)a.attention.status.data) flag|=LIE_ATTN_BLOCK_ATTENTION;
        if (*(const unsigned*)a.gate.status.data) flag|=LIE_ATTN_BLOCK_GATE;
    }
    if (i<a.prep.rows && (((const unsigned*)a.index.row_status.data)[i] || ((const unsigned*)a.selection.status.data)[i])) flag|=LIE_ATTN_BLOCK_INDEX;
    if (i<n && !*(const unsigned*)a.gate.status.data && !isfinite(__bfloat162float(((const __nv_bfloat16*)a.output.output.data)[i]))) flag|=LIE_ATTN_BLOCK_PROJECTION;
    if (flag) atomicOr((unsigned*)a.status.data,flag);
}
}
extern "C" lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if (r==cudaSuccess) { size_t n=(size_t)a->output.m*a->output.n;check<<<(n+255)/256,256,0,stream>>>(*a,n);r=cudaGetLastError(); }
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA attention candidate check: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
