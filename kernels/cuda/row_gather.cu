/* SPDX-License-Identifier: MIT */
/* Original Torch index_select(0, ends) bit-copy for contiguous BF16/F32 rows. */
#include "lie/cuda_row_gather.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
template <typename T> __global__ void gather_rows(const T *source,const int64_t *indices,
    T *destination,uint32_t source_rows,uint32_t selected_rows,uint32_t row_elements,
    uint32_t *status) {
    uint64_t at=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    uint64_t total=(uint64_t)selected_rows*row_elements;
    if(at>=total)return;
    uint32_t row=(uint32_t)(at/row_elements);
    int64_t chosen=indices[row];
    if(chosen<0 || (uint64_t)chosen>=source_rows) {
        atomicOr(status,1u);return;
    }
    destination[at]=source[(uint64_t)chosen*row_elements+at%row_elements];
}
extern "C" lie_status lie_cuda_row_gather_enqueue(const lie_cuda_row_gather_args *a,lie_error *e) {
    lie_cuda_row_gather_sizes sizes;
    lie_status s=lie_cuda_row_gather_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t code=cudaSuccess;
    if(a->clear_status) {
        code=cudaMemsetAsync(a->status.data,0,4,stream);
        if(code!=cudaSuccess) {
            if(e)snprintf(e->message,sizeof(e->message),"CUDA row gather failed: %s",cudaGetErrorString(code));
            return LIE_BACKEND_FAILED;
        }
    }
    uint64_t total=(uint64_t)a->selected_rows*a->row_elements;
    unsigned grid=(unsigned)((total+255)/256);
    if(a->element_bytes==2)
        gather_rows<uint16_t><<<grid,256,0,stream>>>((const uint16_t*)a->source.data,
            (const int64_t*)a->indices.data,(uint16_t*)a->destination.data,
            a->source_rows,a->selected_rows,a->row_elements,(uint32_t*)a->status.data);
    else
        gather_rows<uint32_t><<<grid,256,0,stream>>>((const uint32_t*)a->source.data,
            (const int64_t*)a->indices.data,(uint32_t*)a->destination.data,
            a->source_rows,a->selected_rows,a->row_elements,(uint32_t*)a->status.data);
    code=cudaGetLastError();if(code==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA row gather failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
