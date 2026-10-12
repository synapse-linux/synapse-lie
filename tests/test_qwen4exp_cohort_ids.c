/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_state.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

static int32_t host_ids[16],device_ids[16];
static uint32_t calls;
static void *copy_dst;static const void *copy_src;static size_t copy_bytes;
static cudaStream_t copy_stream;static cudaError_t copy_error;

cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *a,const void *p) {
    memset(a,0,sizeof(*a));uintptr_t at=(uintptr_t)p;
#if CUDART_VERSION >= 10000
    if(at>=(uintptr_t)host_ids&&at<(uintptr_t)(host_ids+16))a->type=cudaMemoryTypeHost;
    else if(at>=(uintptr_t)device_ids&&at<(uintptr_t)(device_ids+16))a->type=cudaMemoryTypeDevice;
    else return cudaErrorInvalidValue;
#else
    if(at>=(uintptr_t)host_ids&&at<(uintptr_t)(host_ids+16))a->memoryType=cudaMemoryTypeHost;
    else if(at>=(uintptr_t)device_ids&&at<(uintptr_t)(device_ids+16))a->memoryType=cudaMemoryTypeDevice;
    else return cudaErrorInvalidValue;
#endif
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,
    enum cudaMemcpyKind kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyHostToDevice);++calls;copy_dst=dst;copy_src=src;
    copy_bytes=bytes;copy_stream=stream;return copy_error;
}
const char *cudaGetErrorString(cudaError_t e) {(void)e;return "mock CUDA error";}

int main(void) {
    lie_error e={0};host_ids[0]=17;host_ids[1]=22;
    lie_cuda_span host={host_ids,sizeof(host_ids)},device={device_ids,sizeof(device_ids)};
    assert(lie_cuda_qwen4exp_cohort_ids_upload(host,device,2u,100u,(void *)1,&e)==LIE_OK);
    assert(calls==1u&&copy_dst==device_ids&&copy_src==host_ids&&
        copy_bytes==2u*sizeof(int32_t)&&copy_stream==(cudaStream_t)1);
    host_ids[1]=-1;calls=0;
    assert(lie_cuda_qwen4exp_cohort_ids_upload(host,device,2u,100u,(void *)1,&e)==LIE_INVALID&&calls==0u);
    host_ids[1]=22;host.bytes=sizeof(int32_t);calls=0;
    assert(lie_cuda_qwen4exp_cohort_ids_upload(host,device,2u,100u,(void *)1,&e)==LIE_BUFFER_SMALL&&calls==0u);
    host.bytes=sizeof(host_ids);calls=0;copy_error=cudaErrorUnknown;
    assert(lie_cuda_qwen4exp_cohort_ids_upload(host,device,2u,100u,(void *)1,&e)==LIE_BACKEND_FAILED&&calls==1u);
    copy_error=cudaSuccess;calls=0;
    assert(lie_cuda_qwen4exp_cohort_ids_upload(host,host,2u,100u,(void *)1,&e)==LIE_INVALID&&calls==0u);
    return 0;
}
