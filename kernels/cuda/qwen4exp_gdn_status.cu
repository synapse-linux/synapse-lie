/* SPDX-License-Identifier: MIT */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr uint32_t fault_nonfinite=0x80000000u;
constexpr uint32_t threads=256u;
constexpr uint32_t max_blocks=256u;

__global__ void qwen4exp_gdn_status_kernel(const float *state,size_t state_count,
    const __nv_bfloat16 *convolution,size_t convolution_count,
    const __nv_bfloat16 *last_output,size_t output_count,uint32_t *status) {
    const size_t first=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    const size_t stride=(size_t)gridDim.x*blockDim.x;
    bool bad=false;
    for(size_t i=first;i<state_count;i+=stride)bad|=!isfinite(state[i]);
    for(size_t i=first;i<convolution_count;i+=stride)
        bad|=!isfinite(__bfloat162float(convolution[i]));
    for(size_t i=first;i<output_count;i+=stride)
        bad|=!isfinite(__bfloat162float(last_output[i]));
    if(bad)atomicOr(status,fault_nonfinite);
}
}

extern "C" int lie_cuda_qwen4exp_gdn_status_or_async(void *stream,
    const void *state,uint64_t state_bytes,const void *convolution,
    uint64_t convolution_bytes,const void *last_output,uint64_t output_bytes,
    void *status) {
    if(!stream||!state||!convolution||!last_output||!status||
       state_bytes%sizeof(float)||convolution_bytes%sizeof(__nv_bfloat16)||
       output_bytes%sizeof(__nv_bfloat16))return (int)cudaErrorInvalidValue;
    const size_t state_count=(size_t)(state_bytes/sizeof(float));
    const size_t convolution_count=(size_t)(convolution_bytes/sizeof(__nv_bfloat16));
    const size_t output_count=(size_t)(output_bytes/sizeof(__nv_bfloat16));
    size_t maximum=state_count;
    if(convolution_count>maximum)maximum=convolution_count;
    if(output_count>maximum)maximum=output_count;
    if(!maximum)return (int)cudaErrorInvalidValue;
    size_t blocks=(maximum+threads-1u)/threads;
    if(blocks>max_blocks)blocks=max_blocks;
    qwen4exp_gdn_status_kernel<<<(uint32_t)blocks,threads,0,
        static_cast<cudaStream_t>(stream)>>>(static_cast<const float *>(state),
        state_count,static_cast<const __nv_bfloat16 *>(convolution),
        convolution_count,static_cast<const __nv_bfloat16 *>(last_output),
        output_count,static_cast<uint32_t *>(status));
    return (int)cudaGetLastError();
}

extern "C" int lie_cuda_qwen4exp_gdn_status_reset_async(void *stream,
    void *status) {
    if(!stream||!status)return (int)cudaErrorInvalidValue;
    return (int)cudaMemsetAsync(status,0,sizeof(uint32_t),
        static_cast<cudaStream_t>(stream));
}
