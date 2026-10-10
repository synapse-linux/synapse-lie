// SPDX-License-Identifier: MIT
#include "lie/cuda_status_collect.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
__global__ void collect(const lie_cuda_status_source *sources,unsigned n,unsigned *result) {
    const lie_cuda_status_source source=sources[blockIdx.x];
    unsigned local=0;
    for(unsigned i=threadIdx.x;i<source.count;i+=blockDim.x)local|=source.words[i];
    for(unsigned offset=16;offset;offset/=2)local|=__shfl_down_sync(0xffffffffu,local,offset);
    if((threadIdx.x&31)==0 && local)atomicOr(result,local);
}
}
extern "C" lie_status lie_cuda_status_collect_enqueue(const lie_cuda_status_collect_args *a,lie_error *e) {
    lie_status s=lie_cuda_status_collect_stage_enqueue(a,1,e);if(s!=LIE_OK)return s;
    return lie_cuda_status_collect_finish_enqueue(a,1,e);
}
extern "C" lie_status lie_cuda_status_collect_stage_enqueue(const lie_cuda_status_collect_args *a,
    uint32_t reset,lie_error *e) {
    if(reset>1) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA status reset selector");
        return LIE_INVALID;
    }
    lie_status s=lie_cuda_status_collect_validate(a,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    cudaError_t code=reset?cudaMemsetAsync(a->device_result.data,0,4,stream):cudaSuccess;
    if(code==cudaSuccess)code=cudaMemcpyAsync(a->device_sources.data,a->host_sources,
        static_cast<size_t>(a->count)*sizeof(lie_cuda_status_source),cudaMemcpyHostToDevice,stream);
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "CUDA status descriptor staging failed: %s; drain stream",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_status_collect_finish_enqueue(const lie_cuda_status_collect_args *a,
    uint32_t report,lie_error *e) {
    if(report>1) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA status report selector");
        return LIE_INVALID;
    }
    lie_status s=lie_cuda_status_collect_validate(a,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    collect<<<a->count,256,0,stream>>>(
        static_cast<const lie_cuda_status_source*>(a->device_sources.data),
        a->count,static_cast<unsigned*>(a->device_result.data));
    cudaError_t code=cudaGetLastError();
    if(code==cudaSuccess && report)code=cudaMemcpyAsync(a->host_result,a->device_result.data,
        4,cudaMemcpyDeviceToHost,stream);
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "CUDA status collection failed: %s; drain stream",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
