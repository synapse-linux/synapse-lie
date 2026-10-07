/* SPDX-License-Identifier: MIT */
#include "cuda_row_reduce_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>

static lie_status enqueue(const lie_cuda_row_reduce_args *a,uint32_t first,uint32_t last,lie_error *e) {
    lie_cuda_row_reduce_sizes z;
    lie_status r=lie_cuda_row_reduce_validate(a,&z,e);
    if(r!=LIE_OK)return r;
    for(uint32_t op=first;op<last;++op) {
        if(z.semaphore_bytes && (op==LIE_ROW_MAX_INDEX || op==LIE_ROW_AMAX || op==LIE_ROW_SUM)) {
            void *counters=(unsigned char *)a->scratch.data+z.semaphore_offset;
            cudaError_t status=cudaMemsetAsync(counters,0,(size_t)z.semaphore_bytes,a->stream);
            if(status!=cudaSuccess) {
                if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
                return LIE_BACKEND_FAILED;
            }
        }
        r=lie_cuda_row_reduce_launch(op,a,&z,e);
        if(r!=LIE_OK)return r;
    }
    return LIE_OK;
}
lie_status lie_cuda_row_reduce_enqueue(const lie_cuda_row_reduce_args *a,lie_error *e) {return enqueue(a,0,LIE_ROW_STEPS,e);}
lie_status lie_cuda_row_reduce_enqueue_lse(const lie_cuda_row_reduce_args *a,lie_error *e) {return enqueue(a,LIE_ROW_AMAX,LIE_ROW_STEPS,e);}
lie_status lie_cuda_row_reduce_enqueue_max_index(const lie_cuda_row_reduce_args *a,lie_error *e) {return enqueue(a,LIE_ROW_MAX_INDEX,LIE_ROW_AMAX,e);}
