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
    lie_status s=lie_cuda_status_collect_validate(a,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=static_cast<cudaStream_t>(a->stream);
    cudaError_t code=cudaMemsetAsync(a->device_result.data,0,4,stream);
    if(code==cudaSuccess)code=cudaMemcpyAsync(a->device_sources.data,a->host_sources,
        static_cast<size_t>(a->count)*sizeof(lie_cuda_status_source),cudaMemcpyHostToDevice,stream);
    if(code==cudaSuccess) {
        collect<<<a->count,256,0,stream>>>(
            static_cast<const lie_cuda_status_source*>(a->device_sources.data),
            a->count,static_cast<unsigned*>(a->device_result.data));
        code=cudaGetLastError();
    }
    if(code==cudaSuccess)code=cudaMemcpyAsync(a->host_result,a->device_result.data,
        4,cudaMemcpyDeviceToHost,stream);
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "CUDA status collection failed: %s; drain stream",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
