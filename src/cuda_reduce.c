/* SPDX-License-Identifier: MIT */
#include "cuda_reduce_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
lie_status lie_cuda_reduce_enqueue(const lie_cuda_reduce_args *a,lie_error *e) {
    lie_cuda_reduce_sizes z;lie_status r=lie_cuda_reduce_validate(a,&z,e);
    if(r!=LIE_OK)return r;
    if(z.semaphore_bytes) {
        cudaError_t status=cudaMemsetAsync((unsigned char *)a->scratch.data+z.semaphore_offset,
            0,(size_t)z.semaphore_bytes,a->stream);
        if(status!=cudaSuccess) {
            if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
            return LIE_BACKEND_FAILED;
        }
    }
    return lie_cuda_reduce_launch(a,&z,e);
}
