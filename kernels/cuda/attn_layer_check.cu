// SPDX-License-Identifier: MIT
#include "cuda_attn_layer_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
namespace {
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA attention-layer check: %s; drain stream",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
__global__ void check(const unsigned *branch,const int *counts,const __nv_bfloat16 *out,const float *pss,size_t n,size_t pn,unsigned *status,const unsigned *guard) {
    if(guard && *guard) { if(!blockIdx.x && !threadIdx.x)*status=LIE_ATTN_LAYER_UPSTREAM;return; }
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;unsigned flag=(*branch?LIE_ATTN_LAYER_BRANCH:0)|(counts[2]?LIE_ATTN_LAYER_MOE:0);
    if (flag) { if(!i) atomicOr(status,flag);return; }
    if(i<n && !isfinite(__bfloat162float(out[i]))) flag|=LIE_ATTN_LAYER_OUTPUT;
    if(i<pn && !isfinite(pss[i])) flag|=LIE_ATTN_LAYER_PSS;
    if(flag) atomicOr(status,flag);
}
}
extern "C" lie_status lie_cuda_attn_layer_device(const lie_cuda_attn_layer_args *a,lie_error *e) {
    int current=-1;cudaError_t r=cudaGetDevice(&current);if(r!=cudaSuccess) return result(r,e);
    if(current==a->moe.launch.device) return LIE_OK;
    if(e) std::snprintf(e->message,sizeof(e->message),"Attention layer belongs to another CUDA device");return LIE_WRONG_OWNER;
}
static lie_status checked(const lie_cuda_attn_layer_args *a,lie_cuda_span guard,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->attention_hc.stream;cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if(r==cudaSuccess) { size_t n=(size_t)a->attention_hc.rows*a->attention_hc.dims*a->attention_hc.streams;
        check<<<(n+255)/256,256,0,stream>>>((const unsigned*)a->attention.status.data,(const int*)a->moe.plan.counts.data,(const __nv_bfloat16*)a->output.data,(const float*)a->output_pss.data,n,n/256,(unsigned*)a->status.data,(const unsigned*)guard.data);r=cudaGetLastError(); }
    return result(r,e);
}

extern "C" lie_status lie_cuda_attn_layer_check(const lie_cuda_attn_layer_args *a,lie_error *e) { return checked(a,{},e); }
extern "C" lie_status lie_cuda_attn_layer_guard_check(const lie_cuda_attn_layer_args *a,lie_cuda_span guard,lie_error *e) { return checked(a,guard,e); }
