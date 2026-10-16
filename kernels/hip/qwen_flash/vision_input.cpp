// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_vision_input.h"
#include "lie/hip_gpu_resources.h"
#include <hip/hip_runtime.h>
#include <cstdio>
namespace {
lie_status result(hipError_t rc,const char *op,lie_error *e) {
    if(rc==hipSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s: %s",op,hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}
lie_status copy(void *stream,void *dst,const void *src,size_t bytes,lie_error *e) {
    return result(hipMemcpyAsync(dst,src,bytes,hipMemcpyHostToDevice,
        static_cast<hipStream_t>(stream)),"Vision input transfer",e);
}
lie_status drain(void *stream,lie_error *e) {
    return result(hipStreamSynchronize(static_cast<hipStream_t>(stream)),"Vision input completion",e);
}
}
extern "C" lie_status lie_hip_qwen_vision_input_open(uint32_t device,void *stream,
    lie_qwen_vision_input **out,lie_error *e) {
    lie_gpu_resources *memory=nullptr;
    auto rc=lie_hip_gpu_resources_open(device,stream,&memory,e);if(rc)return rc;
    const lie_qwen_vision_input_operations ops{stream,copy,drain};
    const lie_qwen_vision_input_options options{LIE_QWEN_VISION_INPUT_ABI,sizeof(lie_qwen_vision_input_options),{}};
    rc=lie_qwen_vision_input_open(&memory,stream,&ops,&options,out,e);
    // Open transfers no resource on failure; this is an empty metadata owner.
    if(memory){lie_error cleanup{};auto closed=lie_gpu_resources_close(&memory,&cleanup);if(closed!=LIE_OK)return closed;}
    return rc;
}
