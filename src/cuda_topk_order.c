/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original TensorTopK.cpp ordered result flow and same-device contiguous
 * Copy.cu/default native allocator copy at9186a08b2c. Original BSD3 notices:
 * third_party/pytorch-9186a08b2c-{candidates,caching}/LICENSE. */
#include "lie/cuda_topk_order.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status copied(cudaError_t status,lie_error *e) {
    if(status==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
static lie_status copy(lie_cuda_span dst,lie_cuda_span src,uint64_t bytes,void *stream,lie_error *e) {
    TRY(copied(cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,cudaMemcpyDeviceToDevice,stream),e));
    return copied(cudaGetLastError(),e);
}
static lie_status enqueue(const lie_cuda_topk_order_args *a,uint32_t integer,lie_error *e) {
    lie_cuda_topk_order_sizes z;TRY(integer?lie_cuda_topk_order_i64_validate(a,&z,e):lie_cuda_topk_order_validate(a,&z,e));
    /* Check every compiled SDK binding before selection can submit anything.
     * These checks compare version constants; they are not runtime queries. */
    if(z.selection.multiblock)TRY(lie_cuda_topk_scan_check(&a->selection.scan,e));
    if(z.sort.kind!=LIE_CUDA_SORT_IDENTITY)TRY(lie_cuda_sort_sdk_check(&a->sort.sdk,e));
    TRY(integer?lie_cuda_topk_i64_enqueue(&a->selection,e):a->scalar_bytes==4?lie_cuda_topk_enqueue(&a->selection,e):lie_cuda_topk_f64_enqueue(&a->selection,e));
    TRY(integer?lie_cuda_sort_i64_enqueue(&a->sort,e):lie_cuda_sort_enqueue(&a->sort,e));
    if(!a->sort.mode)return LIE_OK;
    lie_cuda_gather_args gather={.abi_version=1,.struct_bytes=sizeof(gather),.rows=a->selection.rows,
        .source_columns=a->selection.k,.columns=a->selection.k,.stream=a->selection.stream,
        .input=a->selection.indices,.indices=a->sort.indices,
        .output=a->gathered_indices,.guard=a->selection.guard};
    TRY(lie_cuda_gather_i64_enqueue(&gather,e));
    TRY(copy(a->selection.indices,a->gathered_indices,z.selection.indices_bytes,a->selection.stream,e));
    return copy(a->selection.values,a->sort.values,z.selection.values_bytes,a->selection.stream,e);
}
lie_status lie_cuda_topk_order_enqueue(const lie_cuda_topk_order_args *a,lie_error *e) {return enqueue(a,0,e);}
lie_status lie_cuda_topk_order_i64_enqueue(const lie_cuda_topk_order_args *a,lie_error *e) {return enqueue(a,1,e);}
