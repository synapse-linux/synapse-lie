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
__global__ void mx_fold(const uint8_t *__restrict__ scale,
                        unsigned int *__restrict__ all_valid,size_t bytes) {
    const size_t at=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at<bytes && (scale[at]<3 || scale[at]>134))atomicAnd(all_valid,0u);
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
extern "C" lie_status lie_cuda_modelopt_mx_fold(const lie_cuda_modelopt_mx_fold_args *a,
                                                  uint32_t *out,lie_error *e) {
    lie_status s=lie_cuda_modelopt_mx_fold_validate(a,e);if(s!=LIE_OK)return s;
    if(!out) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Missing MXFP8 prompt predicate destination");
        return LIE_INVALID;
    }
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    cudaError_t r=cudaMemsetAsync(a->scratch.data,1,4,stream);
    if(r==cudaSuccess) {
        mx_fold<<<static_cast<uint32_t>((a->scale_bytes+255)/256),256,0,stream>>>(
            static_cast<const uint8_t*>(a->scale.data),
            static_cast<unsigned int*>(a->scratch.data),a->scale_bytes);
        r=cudaGetLastError();
    }
    uint32_t valid=0;
    if(r==cudaSuccess)r=cudaMemcpyAsync(&valid,a->scratch.data,4,cudaMemcpyDeviceToHost,stream);
    if(r==cudaSuccess)r=cudaStreamSynchronize(stream);
    if(r!=cudaSuccess) {
        if(e)std::snprintf(e->message,sizeof(e->message),
            "MXFP8 prompt exponent predicate failed: %s; drain stream",cudaGetErrorString(r));
        return LIE_BACKEND_FAILED;
    }
    *out=valid?1u:2u;
    return LIE_OK;
}
