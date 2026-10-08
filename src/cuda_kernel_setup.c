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
