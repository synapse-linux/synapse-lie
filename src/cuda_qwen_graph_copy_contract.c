/* SPDX-License-Identifier: MIT */
#include "lie/cuda_copy.h"
#include "cuda_guard.h"
#include <stdio.h>
lie_status lie_qwen_graph_copy_validate(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,
    lie_cuda_span guard,void *stream,lie_error *e) {
    uintptr_t p=(uintptr_t)input.data,q=(uintptr_t)output.data;
    if(!stream || !bytes || bytes%2 || bytes>SIZE_MAX || !p || !q || p%2 || q%2 ||
       bytes>input.bytes || bytes>output.bytes || bytes>UINTPTR_MAX-p || bytes>UINTPTR_MAX-q ||
       (p!=q && p<q+bytes && q<p+bytes)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid guarded graph-copy loans");
        return LIE_INVALID;
    }
    const lie_cuda_span spans[]={input,output};const uint64_t used[]={bytes,bytes};
    return lie_cuda_guard_spans(guard,spans,used,2,e);
}
lie_status lie_cuda_copy_guard_validate(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,
    lie_cuda_span guard,void *stream,lie_error *e) {
    if(!guard.data) {
        if(e)snprintf(e->message,sizeof(e->message),"Missing immutable CUDA copy guard");
        return LIE_INVALID;
    }
    return lie_qwen_graph_copy_validate(input,output,bytes,guard,stream,e);
}
