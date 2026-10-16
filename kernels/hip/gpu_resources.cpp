// SPDX-License-Identifier: MIT
#include "lie/hip_gpu_resources.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
namespace {
lie_status result(hipError_t rc,const char *operation,lie_error *e) {
    if(rc==hipSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s: %s",operation,hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}
lie_status allocate(void *,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    void *p=nullptr;hipError_t rc=hipSuccess;
    switch(q->kind) {
    case LIE_GPU_DEVICE:rc=hipMalloc(&p,q->bytes);break;
    case LIE_GPU_PINNED:rc=hipHostMalloc(&p,q->bytes,q->flags&LIE_GPU_RESOURCE_MAPPED?hipHostMallocMapped:hipHostMallocDefault);break;
    case LIE_GPU_STREAM: {
        hipStream_t stream=nullptr;rc=hipStreamCreate(&stream);p=stream;break;
    }
    case LIE_GPU_EVENT: {
        hipEvent_t event=nullptr;rc=hipEventCreateWithFlags(&event,q->flags&LIE_GPU_RESOURCE_DISABLE_TIMING?hipEventDisableTiming:hipEventDefault);p=event;break;
    }
    }
    if(p)*out=p;
    return result(rc,"GPU resource allocation",e);
}
lie_status zero(void *,lie_gpu_resource_kind kind,void *p,size_t bytes,void *stream,bool asynchronous,lie_error *e) {
    if(kind==LIE_GPU_PINNED){std::memset(p,0,bytes);return LIE_OK;}
    return result(asynchronous?hipMemsetAsync(p,0,bytes,static_cast<hipStream_t>(stream)):
        hipMemset(p,0,bytes),"GPU resource zero",e);
}
lie_status release(void *,lie_gpu_resource_kind kind,void *p,lie_error *e) {
    hipError_t rc=hipSuccess;
    switch(kind) {
    case LIE_GPU_DEVICE:rc=hipFree(p);break;
    case LIE_GPU_PINNED:rc=hipHostFree(p);break;
    case LIE_GPU_STREAM:rc=hipStreamDestroy(static_cast<hipStream_t>(p));break;
    case LIE_GPU_EVENT:rc=hipEventDestroy(static_cast<hipEvent_t>(p));break;
    }
    return result(rc,"GPU resource release",e);
}
lie_status drain(void *,void *stream,lie_error *e) {
    return result(stream?hipStreamSynchronize(static_cast<hipStream_t>(stream)):hipDeviceSynchronize(),"GPU resource retirement",e);
}
}
extern "C" lie_status lie_hip_gpu_resources_open(uint32_t device,void *stream,
    lie_gpu_resources **out,lie_error *e) {
    const lie_gpu_resource_operations ops{nullptr,allocate,zero,release,drain};
    const lie_gpu_resource_options options{LIE_GPU_RESOURCES_ABI,sizeof(lie_gpu_resource_options),0,0,0,{}};
    return lie_gpu_resources_open(device,stream,&ops,&options,out,e);
}
