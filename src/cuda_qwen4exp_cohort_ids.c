/* SPDX-License-Identifier: MIT */
/* Stage joined physical token IDs for the original Q2 embedding kernel. */
#include "lie/cuda_qwen4exp_state.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&(x<y?y-x<a.bytes:x-y<b.bytes);
}
static int pointer_type(const void *p,enum cudaMemoryType expected) {
    struct cudaPointerAttributes attributes;
    cudaError_t s=cudaPointerGetAttributes(&attributes,p);
    if(s!=cudaSuccess)return 0;
#if CUDART_VERSION >= 10000
    return attributes.type==expected;
#else
    return attributes.memoryType==expected;
#endif
}

lie_status lie_cuda_qwen4exp_cohort_ids_upload(
    lie_cuda_span host_ids,lie_cuda_span device_ids,uint32_t rows,
    uint32_t vocabulary,void *stream,lie_error *e) {
    if(rows<2u||rows>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!vocabulary||!stream)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined token upload geometry");
    const uint64_t bytes=(uint64_t)rows*sizeof(int32_t);
    if(!host_ids.data||!device_ids.data||host_ids.bytes<bytes||device_ids.bytes<bytes||
       (uintptr_t)host_ids.data%_Alignof(int32_t)||
       (uintptr_t)device_ids.data%_Alignof(int32_t)||
       bytes>UINTPTR_MAX-(uintptr_t)host_ids.data||
       bytes>UINTPTR_MAX-(uintptr_t)device_ids.data)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp joined token upload spans are undersized or invalid");
    if(overlap((lie_cuda_span){host_ids.data,bytes},(lie_cuda_span){device_ids.data,bytes}))
        return fail(e,LIE_INVALID,"Qwen4Exp joined token upload HOST and DEVICE spans overlap");
    const int32_t *ids=host_ids.data;
    for(uint32_t i=0;i<rows;++i)if(ids[i]<0||(uint32_t)ids[i]>=vocabulary)
        return fail(e,LIE_INVALID,"Qwen4Exp joined token is outside physical vocabulary");
    if(!pointer_type(host_ids.data,cudaMemoryTypeHost)||
       !pointer_type(device_ids.data,cudaMemoryTypeDevice))
        return fail(e,LIE_INVALID,"Qwen4Exp joined tokens require pinned HOST and DEVICE spans");
    cudaError_t s=cudaMemcpyAsync(device_ids.data,host_ids.data,(size_t)bytes,
        cudaMemcpyHostToDevice,(cudaStream_t)stream);
    if(s!=cudaSuccess) {
        if(e)snprintf(e->message,sizeof(e->message),"Qwen4Exp joined token upload failed: %s",
            cudaGetErrorString(s));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
