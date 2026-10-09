// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of TensorFold v0.6.1 exl3_mm.py::_embed selected by
// forward._embed for the BF16 ModelOpt table; frozen LICENSE/NOTICE apply.
#include "lie/cuda_modelopt_embedding.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
namespace {
__global__ void lookup(const int *__restrict__ ids,const uint16_t *__restrict__ table,
                       uint16_t *__restrict__ output,unsigned *status,
                       int vocab,int dims,int copies) {
    const int row=blockIdx.x;
    const int at=blockIdx.y*256+threadIdx.x*4;
    const int token=ids[row];
    if(token<0 || token>=vocab) {if(threadIdx.x==0)atomicOr(status,1u);return;}
    const uint16_t *source=table+static_cast<size_t>(token)*dims+at;
    uint16_t a=source[0],b=source[1],c=source[2],d=source[3];
    for(int s=0;s<copies;++s) {
        uint16_t *dst=output+(static_cast<size_t>(row)*copies+s)*dims+at;
        dst[0]=a;dst[1]=b;dst[2]=c;dst[3]=d;
    }
}
}
extern "C" lie_status lie_cuda_modelopt_embedding_enqueue(
        const lie_cuda_modelopt_embedding_args *a,lie_error *e) {
    lie_cuda_modelopt_embedding_sizes z;
    lie_status s=lie_cuda_modelopt_embedding_validate(a,&z,e);if(s!=LIE_OK)return s;
    lookup<<<dim3(a->rows,a->dims/256),64,0,static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const int*>(a->ids.data),static_cast<const uint16_t*>(a->table.data),
        static_cast<uint16_t*>(a->output.data),static_cast<unsigned*>(a->status.data),
        a->vocab,a->dims,a->copies);
    cudaError_t r=cudaGetLastError();
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "ModelOpt BF16 embedding failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
