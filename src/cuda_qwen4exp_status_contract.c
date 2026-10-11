/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_status.h"
#include <stdint.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}

lie_status lie_cuda_qwen4exp_status_plan(const lie_cuda_qwen4exp_status_args *a,
    lie_cuda_qwen4exp_status_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_STATUS_ABI||
       a->struct_bytes!=sizeof(*a)||!a->stream||!a->sources||
       !a->source_count||a->source_count>LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
        return invalid(e,"Invalid Qwen4Exp status aggregation request");
    *out=(lie_cuda_qwen4exp_status_sizes){.source_count=a->source_count,
        .result_bytes=sizeof(uint32_t)};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_status_validate(const lie_cuda_qwen4exp_status_args *a,
    lie_cuda_qwen4exp_status_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_status_sizes z;
    lie_status s=lie_cuda_qwen4exp_status_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!a->result.data||a->result.bytes<z.result_bytes||
       (uintptr_t)a->result.data%_Alignof(uint32_t))
        return invalid(e,"Invalid Qwen4Exp aggregated status result span");
    for(uint32_t i=0;i<a->source_count;++i) {
        const lie_cuda_span source=a->sources[i];
        if(!source.data||source.bytes<sizeof(uint32_t)||
           (uintptr_t)source.data%_Alignof(uint32_t))
            return invalid(e,"Invalid Qwen4Exp status source span");
        if(overlaps(source,sizeof(uint32_t),a->result,z.result_bytes))
            return invalid(e,"Qwen4Exp aggregated status aliases a source word");
    }
    *out=z;return LIE_OK;
}
