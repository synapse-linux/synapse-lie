// SPDX-License-Identifier: MIT
// Affine4 token lookup semantics follow TensorFold glue.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c (MIT). Scheduling and fault contract
// are LIE-owned. Copyright (c) 2026 TensorFold contributors; retained notice.
#include "lie/cuda_embedding.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
template<bool GUARDED> __global__ void lookup(lie_cuda_embedding_args a) {
    unsigned *status=(unsigned*)a.status.data;
    if(GUARDED && *(const unsigned*)a.upstream_status.data) {
        if(!threadIdx.x) atomicOr(status,(unsigned)LIE_EMBEDDING_UPSTREAM);return;
    }
    unsigned row=blockIdx.y;int token=((const int*)a.ids.data)[row];
    if(token<0 || (unsigned)token>=a.vocab) { if(!threadIdx.x)atomicOr(status,(unsigned)LIE_EMBEDDING_ID);return; }
    unsigned d=blockIdx.x*128+threadIdx.x;if(d>=a.dims)return; // Whole warps only.
    size_t i=(size_t)(unsigned)token*a.dims+d;
    unsigned q=(((const unsigned*)a.words.data)[i/8]>>(4*(i%8)))&15;
    float s=__bfloat162float(((const __nv_bfloat16*)a.scales.data)[i/32]);
    float b=__bfloat162float(((const __nv_bfloat16*)a.biases.data)[i/32]);
    __nv_bfloat16 v=__float2bfloat16_rn(__fmaf_rn((float)q,s,b));
    if(__any_sync(0xffffffffu,!isfinite(s) || !isfinite(b) || !isfinite(__bfloat162float(v)))) {
        if(!(threadIdx.x%32))atomicOr(status,(unsigned)LIE_EMBEDDING_NUMERIC);return;
    }
    for(unsigned c=0;c<a.copies;++c)((__nv_bfloat16*)a.output.data)[((size_t)row*a.copies+c)*a.dims+d]=v;
}
}
extern "C" lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) {
    lie_cuda_embedding_sizes s;lie_status r=lie_cuda_embedding_validate(a,&s,e);if(r!=LIE_OK)return r;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);
    if(c==cudaSuccess) {
        dim3 grid((a->dims+127)/128,a->rows);
        if(a->upstream_status.data)lookup<true><<<grid,128,0,stream>>>(*a);
        else lookup<false><<<grid,128,0,stream>>>(*a);
        c=cudaGetLastError();
    }
    if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA embedding failed: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED;
}
