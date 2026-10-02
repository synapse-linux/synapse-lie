// SPDX-License-Identifier: MIT
#ifndef LIE_GDN_CUH
#define LIE_GDN_CUH
#include "cuda_gdn_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
template <typename T> static inline T* gp(const lie_cuda_gdn_args *a,lie_cuda_gdn_buffer i) {
    return static_cast<T*>(a->buffers[i].data);
}
static inline cudaStream_t gs(const lie_cuda_gdn_args *a) { return static_cast<cudaStream_t>(a->stream); }
static inline lie_status gr(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA DeltaNet failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
#endif
