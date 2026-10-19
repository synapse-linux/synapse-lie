// SPDX-License-Identifier: MIT
// SDK-only leaves for the original weight-transfer pipeline. No scheduling.
#include "lie/hip_weight_upload.h"
#include <hip/hip_runtime.h>
#include <cstdio>
namespace {
lie_status result(hipError_t rc,lie_error *e) {
    if(rc==hipSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}
lie_status host_allocate(void *,size_t bytes,void **out,lie_error *e) {
    return result(hipHostMalloc(out,bytes),e);
}
lie_status stream_create(void *,void **out,lie_error *e) {
    hipStream_t stream=nullptr;auto rc=hipStreamCreateWithFlags(&stream,hipStreamNonBlocking);
    if(stream)*out=stream;
    return result(rc,e);
}
lie_status copy(void *,void *stream,void *destination,const void *source,size_t bytes,lie_error *e) {
    return result(hipMemcpyAsync(destination,source,bytes,hipMemcpyHostToDevice,static_cast<hipStream_t>(stream)),e);
}
lie_status drain(void *,void *stream,lie_error *e) {
    return result(hipStreamSynchronize(static_cast<hipStream_t>(stream)),e);
}
lie_status stream_release(void *,void *stream,lie_error *e) {
    return result(hipStreamDestroy(static_cast<hipStream_t>(stream)),e);
}
lie_status host_release(void *,void *buffer,lie_error *e) {return result(hipHostFree(buffer),e);}
}
extern "C" lie_status lie_hip_weight_upload_open(const lie_weight_upload_region *regions,
    size_t count,lie_weight_upload **out,lie_error *e) {
    const lie_weight_upload_operations ops{nullptr,host_allocate,stream_create,copy,drain,stream_release,host_release};
    return lie_weight_upload_open(regions,count,&ops,out,e);
}
