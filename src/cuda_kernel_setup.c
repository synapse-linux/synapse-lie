/* SPDX-License-Identifier: MIT */
/* Shared C17 SDK binding; model-independent control, no numerical forward. */
#include "lie/cuda_kernel_setup.h"
#include <cuda_runtime_api.h>
#include <limits.h>
#include <stdio.h>

static lie_status configure(void *context,const void *kernel,uint32_t property,
                            uint64_t value,lie_error *e) {
    (void)context;
    if(!kernel || property!=LIE_KERNEL_SETUP_SHARED_LIMIT || !value || value>INT_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid CUDA kernel shared-memory limit");
        return LIE_INVALID;
    }
    cudaError_t r=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)value);
    if(r==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA kernel setup failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}

lie_status lie_cuda_kernel_setup_shared(lie_kernel_setup *setup,const void *kernel,
                                       uint64_t shared,lie_error *e) {
    if(setup)return lie_kernel_setup_require(setup,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,
        shared,configure,NULL,e);
    return configure(NULL,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,shared,e);
}

static lie_status capacity(void *context,const void *kernel,uint32_t property,
                           uint64_t parameter,uint64_t *out,lie_error *e) {
    (void)context;
    uint32_t threads=(uint32_t)(parameter>>32),shared=(uint32_t)parameter;
    if(!kernel || property!=LIE_KERNEL_SETUP_LAUNCH_CAPACITY || !threads || threads>INT_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid CUDA kernel launch-capacity query");
        return LIE_INVALID;
    }
    int per_sm=0,device=0,sms=0;
    cudaError_t r=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,kernel,(int)threads,(size_t)shared);
    if(r==cudaSuccess)r=cudaGetDevice(&device);
    if(r==cudaSuccess)r=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(r!=cudaSuccess) {
        if(e)snprintf(e->message,sizeof(e->message),"CUDA kernel capacity query failed: %s; drain stream",cudaGetErrorString(r));
        return LIE_BACKEND_FAILED;
    }
    if(sms<=0) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid CUDA kernel launch-capacity result");
        return LIE_BACKEND_FAILED;
    }
    uint64_t blocks=(uint64_t)(per_sm<1?1:per_sm)*(uint32_t)sms;
    if(blocks>UINT32_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"CUDA kernel launch capacity exceeds U32");
        return LIE_RESOURCE_LIMIT;
    }
    *out=blocks;return LIE_OK;
}
lie_status lie_cuda_kernel_setup_capacity(lie_kernel_setup *setup,const void *kernel,
    uint32_t threads,uint32_t shared,uint64_t *out,lie_error *e) {
    uint64_t parameter=((uint64_t)threads<<32)|shared;
    if(setup)return lie_kernel_setup_query(setup,kernel,LIE_KERNEL_SETUP_LAUNCH_CAPACITY,
        parameter,capacity,NULL,out,e);
    uintptr_t x=(uintptr_t)out,y=(uintptr_t)e;
    if(!x || x%_Alignof(uint64_t) || x>UINTPTR_MAX-sizeof(*out))return LIE_INVALID;
    if(e && (y%_Alignof(lie_error) || y>UINTPTR_MAX-sizeof(*e) ||
       (x<=y?y-x<sizeof(*out):x-y<sizeof(*e))))return LIE_INVALID;
    return capacity(NULL,kernel,LIE_KERNEL_SETUP_LAUNCH_CAPACITY,parameter,out,e);
}
