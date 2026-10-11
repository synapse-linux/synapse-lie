/* SPDX-License-Identifier: MIT */
#include <cuda_runtime.h>
#include "lie/cuda_qwen4exp_status.h"
#include <stdint.h>

namespace {
constexpr uint32_t source_limit=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT;
struct status_sources { const uint32_t *data[source_limit];uint32_t count; };

__global__ void status_or_kernel(status_sources sources,uint32_t *result) {
    if(blockIdx.x||threadIdx.x)return;
    uint32_t value=0;
    for(uint32_t i=0;i<sources.count;++i)value|=*sources.data[i];
    *result=value;
}
}

extern "C" int lie_cuda_qwen4exp_status_or_async(void *stream,
    const void *const *sources,uint32_t count,void *result) {
    if(!stream||!sources||!count||count>source_limit||!result)return (int)cudaErrorInvalidValue;
    status_sources batch{};batch.count=count;
    for(uint32_t i=0;i<count;++i)batch.data[i]=static_cast<const uint32_t *>(sources[i]);
    status_or_kernel<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(batch,
        static_cast<uint32_t *>(result));
    return (int)cudaGetLastError();
}
