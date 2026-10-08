// SPDX-License-Identifier: MIT AND Apache-2.0
// Affine4 token lookup semantics follow TensorFold glue.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c (MIT). Scheduling and fault contract
// are LIE-owned. Copyright (c) 2026 TensorFold contributors; retained notice.
// Current one-group/one-warp and constant copy dispatch follows frozen
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain
// third_party/TensorFold-LICENSE and tensorfold-v061-path/{LICENSE,NOTICE}.
#include "lie/cuda_embedding.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
template<bool GUARDED,unsigned D,unsigned COPIES> __global__ void lookup(lie_cuda_embedding_args a) {
    unsigned *status=(unsigned*)a.status.data;
    if constexpr(GUARDED) {
        if(*(const unsigned*)a.upstream_status.data) {
            if(!threadIdx.x)atomicOr(status,(unsigned)LIE_EMBEDDING_UPSTREAM);return;
        }
    }
    const unsigned dims=D?D:a.dims,row=blockIdx.x,group=blockIdx.y,lane=threadIdx.x;
    int token=lane?0:((const int*)a.ids.data)[row];
    token=__shfl_sync(0xffffffffu,token,0);
    if(token<0 || (unsigned)token>=a.vocab) { if(!lane)atomicOr(status,(unsigned)LIE_EMBEDDING_ID);return; }
    size_t at=(size_t)(unsigned)token*(dims/32)+group;
    // Original words[4] expands to values[32] inside one warp. Each word
    // is fetched once; all lanes receive their eight-nibble source word.
    unsigned word=lane<4?((const unsigned*)a.words.data)[at*4+lane]:0;
    word=__shfl_sync(0xffffffffu,word,lane/8);
    unsigned q=(word>>(4*(lane%8)))&15;
    float s=lane?0:__bfloat162float(((const __nv_bfloat16*)a.scales.data)[at]);
    float b=lane?0:__bfloat162float(((const __nv_bfloat16*)a.biases.data)[at]);
    s=__shfl_sync(0xffffffffu,s,0);b=__shfl_sync(0xffffffffu,b,0);
    __nv_bfloat16 v=__float2bfloat16_rn(__fmaf_rn((float)q,s,b));
    if(__any_sync(0xffffffffu,!isfinite(s) || !isfinite(b) || !isfinite(__bfloat162float(v)))) {
        if(!lane)atomicOr(status,(unsigned)LIE_EMBEDDING_NUMERIC);return;
    }
#pragma unroll
    for(unsigned c=0;c<COPIES;++c)((__nv_bfloat16*)a.output.data)[((size_t)row*COPIES+c)*dims+group*32+lane]=v;
}
template<unsigned D,unsigned COPIES> void launch(const lie_cuda_embedding_args &a) {
    dim3 grid(a.rows,a.dims/32);cudaStream_t stream=(cudaStream_t)a.stream;
    if(a.upstream_status.data)lookup<true,D,COPIES><<<grid,32,0,stream>>>(a);
    else lookup<false,D,COPIES><<<grid,32,0,stream>>>(a);
}
template<unsigned D> void copies(const lie_cuda_embedding_args &a) {
    switch(a.copies) {
        case 1:launch<D,1>(a);break;case 2:launch<D,2>(a);break;
        case 4:launch<D,4>(a);break;case 8:launch<D,8>(a);break;
    }
}
}
extern "C" lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) {
    lie_cuda_embedding_sizes s;lie_status r=lie_cuda_embedding_validate(a,&s,e);if(r!=LIE_OK)return r;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);
    if(c==cudaSuccess) {
        if(a->dims==2560)copies<2560>(*a);else copies<0>(*a);
        c=cudaGetLastError();
    }
    if(c==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA embedding failed: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED;
}
