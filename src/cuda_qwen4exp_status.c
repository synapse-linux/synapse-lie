/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_status.h"
#include <stdio.h>

extern int lie_cuda_qwen4exp_status_or_async(void *,const void *const *,uint32_t,void *);

lie_status lie_cuda_qwen4exp_status_enqueue(const lie_cuda_qwen4exp_status_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_status_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_status_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    (void)sizes;
    const void *sources[LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT];
    for(uint32_t i=0;i<a->source_count;++i)sources[i]=a->sources[i].data;
    int code=lie_cuda_qwen4exp_status_or_async(a->stream,sources,a->source_count,a->result.data);
    if(code!=0) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Qwen4Exp status aggregation launch failed (CUDA error %d)",code);
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
