// SPDX-License-Identifier: MIT
// Guarded exact-byte finish copies; no model arithmetic or state publication.
#include "cuda_qwen_graph_internal.h"
#include "lie/cuda_copy.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void copy(const unsigned short *input,unsigned short *output,size_t n,const unsigned *guard) {
    if(*guard)return;
    size_t at=(size_t)blockIdx.x*256+threadIdx.x;
    for(;at<n;at+=(size_t)gridDim.x*256)output[at]=input[at];
}
}
extern "C" lie_status lie_qwen_graph_copy_enqueue(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,
    lie_cuda_span guard,void *stream,lie_error *e) {
    lie_status s=lie_qwen_graph_copy_validate(input,output,bytes,guard,stream,e);if(s!=LIE_OK)return s;
    if(input.data==output.data)return LIE_OK;
    size_t n=(size_t)(bytes/2),blocks=(n+255)/256;if(blocks>65535)blocks=65535;
    copy<<<(unsigned)blocks,256,0,(cudaStream_t)stream>>>((const unsigned short*)input.data,(unsigned short*)output.data,n,(const unsigned*)guard.data);
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA graph-copy submission failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_copy_guard_enqueue(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,
    lie_cuda_span guard,void *stream,lie_error *e) {
    lie_status s=lie_cuda_copy_guard_validate(input,output,bytes,guard,stream,e);
    return s==LIE_OK?lie_qwen_graph_copy_enqueue(input,output,bytes,guard,stream,e):s;
}
