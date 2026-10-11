/* SPDX-License-Identifier: MIT */
/* Queue the already gathered original BF16 PLE rows on the shared compute queue. */
#include "lie/cuda_qwen4exp_ple_upload.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static int span_has(lie_cuda_span s,uint64_t bytes) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&!(p%2u)&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static lie_status cuda_failure(lie_error *e,cudaError_t code,const char *what) {
    if(e)snprintf(e->message,sizeof(e->message),"%s: %s",what,cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static int pointer_type(const void *pointer,enum cudaMemoryType expected) {
    struct cudaPointerAttributes attributes;
    cudaError_t code=cudaPointerGetAttributes(&attributes,pointer);
    if(code!=cudaSuccess)return 0;
#if CUDART_VERSION >= 10000
    return attributes.type==expected;
#else
    return attributes.memoryType==expected;
#endif
}

lie_status lie_cuda_qwen4exp_ple_words_upload_enqueue(
    lie_cuda_span host_rows,lie_cuda_span device_words,uint64_t bytes,
    void *stream,lie_error *e) {
    if(!stream||!bytes||!span_has(host_rows,bytes)||!span_has(device_words,bytes)||
       overlaps(host_rows,bytes,device_words,bytes))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE host/device upload spans");
    if(!pointer_type(host_rows.data,cudaMemoryTypeHost))
        return fail(e,LIE_INVALID,"Qwen4Exp PLE H2D source must be pinned host storage");
    if(!pointer_type(device_words.data,cudaMemoryTypeDevice))
        return fail(e,LIE_INVALID,"Qwen4Exp PLE WORDS destination must be device storage");
    cudaError_t code=cudaMemcpyAsync(device_words.data,host_rows.data,(size_t)bytes,
        cudaMemcpyHostToDevice,(cudaStream_t)stream);
    if(code!=cudaSuccess)return cuda_failure(e,code,"Qwen4Exp PLE H2D upload failed");
    return LIE_OK;
}
