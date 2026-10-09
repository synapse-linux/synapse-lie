// SPDX-License-Identifier: MIT AND Apache-2.0
// Ordered column assignment from pinned TensorFold v0.6.1
// cuda/nvfp4/linear.py::Concat; see frozen LICENSE/NOTICE.
#include "lie/cuda_modelopt_face.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
namespace {
__global__ void copy_columns(const uint16_t *__restrict__ src,
                             uint16_t *__restrict__ dst,size_t cells,
                             int total_n,int run_n,int column) {
    const size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at>=cells)return;
    const size_t row=at/run_n,col=at%run_n;
    dst[row*total_n+column+col]=src[at];
}
}
extern "C" lie_status lie_cuda_modelopt_column_copy_enqueue(
        const lie_cuda_modelopt_column_copy_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_column_copy_validate(a,e);if(s!=LIE_OK)return s;
    const uint64_t cells=static_cast<uint64_t>(a->m)*a->run_n;
    copy_columns<<<static_cast<uint32_t>((cells+255)/256),256,0,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const uint16_t*>(a->source.data),
        static_cast<uint16_t*>(a->output.data),cells,a->total_n,a->run_n,a->column);
    cudaError_t r=cudaGetLastError();
    if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "ModelOpt face column copy failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
