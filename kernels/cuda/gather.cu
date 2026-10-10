/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original numerical definitions retained in gather_pinned.cuh. BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE. C17 owns submission. */
#include "cuda_gather_internal.h"
#include "gather_pinned.cuh"
#include <cstdio>
extern "C" lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *a,
    const lie_cuda_gather_sizes *z,lie_error *e) {
    using namespace lie_gather_pinned;
    cudaError_t status=launch_original<8>(a,z);
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_gather_bf16_launch(const lie_cuda_gather_args *a,
    const lie_cuda_gather_sizes *z,lie_error *e) {
    using namespace lie_gather_pinned;
    cudaError_t status=launch_original<2>(a,z);
    if(status==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
