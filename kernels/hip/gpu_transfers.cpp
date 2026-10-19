// SPDX-License-Identifier: MIT
#include "lie/hip_gpu_transfers.h"
#include <hip/hip_runtime.h>
#include <cstdio>
namespace {
lie_status result(hipError_t rc,lie_error *e) {
    if(rc==hipSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"GPU transfer: %s",hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}
lie_status copy(void *,void *dst,const void *src,size_t bytes,
    lie_gpu_transfer_direction direction,void *stream,lie_error *e) {
    return result(hipMemcpyAsync(dst,src,bytes,direction==LIE_GPU_UPLOAD?
        hipMemcpyHostToDevice:hipMemcpyDeviceToHost,static_cast<hipStream_t>(stream)),e);
}
lie_status drain(void *,void *stream,lie_error *e) {
    return result(hipStreamSynchronize(static_cast<hipStream_t>(stream)),e);
}
}
extern "C" lie_status lie_hip_gpu_transfers_open(void *stream,lie_gpu_transfers **out,lie_error *e) {
    const lie_gpu_transfer_operations ops{nullptr,copy,drain};
    const lie_gpu_transfer_options options{LIE_GPU_TRANSFERS_ABI,sizeof(lie_gpu_transfer_options),0,{}};
    return lie_gpu_transfers_open(stream,&ops,&options,out,e);
}
