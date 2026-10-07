/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 _shares ordered tensor control, outside HTTP/clients. */
#include "cuda_nucleus_shares_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status status_=(x);if(status_!=LIE_OK)return status_;} while(0)
static lie_status copy(lie_cuda_span dst,lie_cuda_span src,uint64_t bytes,int kind,void *stream,lie_error *e) {
    cudaError_t status=cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,kind,stream);
    if(status==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_nucleus_shares_begin(const lie_cuda_nucleus_shares_args *a,lie_error *e) {
    lie_cuda_nucleus_shares_sizes z;TRY(lie_cuda_nucleus_shares_validate(a,&z,e));
    lie_cuda_nucleus_shares_parts p;lie_cuda_nucleus_shares_parts_init(a,&z,&p);
    TRY(lie_cuda_topk_order_enqueue(&a->ordered,e));
    TRY(lie_cuda_pointwise_enqueue(&p.points[0],e)); /* Keep original ADD0. */
    if(z.pad)for(uint32_t i=0;i<2;++i) {
        TRY(lie_cuda_pointwise_enqueue(&p.points[i+1],e));
        TRY(lie_cuda_cat_enqueue(&p.cats[i],e));
    }
    TRY(lie_cuda_gather_i64_enqueue(&p.gather,e));
    if(z.pad) {
        TRY(lie_cuda_pointwise_enqueue(&p.points[3],e)); /* Original CUDA zero_ -> fill_(0). */
        TRY(lie_cuda_cat_enqueue(&p.cats[2],e));
    }
    int64_t width=z.width;memcpy(a->host_shard.data,&width,8);
    /* Original tensor([[width]],device=CUDA) uses an8-byte H2D and HOST sync.
     * Preserve its frontier via existing reactive retirement before phase2. */
    return copy(a->shard,a->host_shard,8,cudaMemcpyHostToDevice,a->ordered.selection.stream,e);
}
lie_status lie_cuda_nucleus_shares_after_shard_retired(const lie_cuda_nucleus_shares_args *a,lie_error *e) {
    lie_cuda_nucleus_shares_sizes z;TRY(lie_cuda_nucleus_shares_validate(a,&z,e));
    lie_cuda_nucleus_shares_parts p;lie_cuda_nucleus_shares_parts_init(a,&z,&p);
    TRY(lie_cuda_reduce_enqueue(&p.sum,e));
    TRY(lie_cuda_cat_enqueue(&p.cats[3],e));
    return copy(a->host_packet,a->packet,z.packet_bytes,cudaMemcpyDeviceToHost,a->ordered.selection.stream,e);
}
static int overlaps(lie_cuda_span s,uint64_t bytes,uintptr_t p,uint64_t n) {
    uintptr_t q=(uintptr_t)s.data;return bytes && n && p<q+bytes && q<p+n;
}
lie_status lie_cuda_nucleus_shares_view_retired(const lie_cuda_nucleus_shares_args *a,const uint64_t *positions,
    const lie_sampling *sampling,double min_p,lie_nucleus_args *out,lie_error *e) {
    lie_cuda_nucleus_shares_sizes z;TRY(lie_cuda_nucleus_shares_validate(a,&z,e));
    uintptr_t dst=(uintptr_t)out,pos=(uintptr_t)positions;
    if(!out || !positions || !sampling || !isfinite(sampling->temperature) || sampling->temperature<=0.0 ||
        sampling->top_k || !isfinite(sampling->top_p) || sampling->top_p<0.0 || sampling->top_p>1.0 ||
        !isfinite(min_p) || min_p<0.0 || min_p>1.0 ||
        sizeof(*out)>UINTPTR_MAX-dst || (uint64_t)z.rows*8>UINTPTR_MAX-pos || pos%8)
        goto invalid;
    if(overlaps(a->host_packet,z.packet_bytes,dst,sizeof(*out)) ||
        overlaps(a->host_values,z.rows>1?z.value_bytes:0,dst,sizeof(*out)) ||
        overlaps(a->host_values,z.rows>1?z.value_bytes:0,pos,(uint64_t)z.rows*8))goto invalid;
    lie_nucleus_args result={.abi_version=1,.struct_bytes=sizeof(result),.rows=z.rows,.world=1,.count=z.count,
        .values=z.rows>1?a->host_values.data:a->host_packet.data,
        .ids=(const int64_t *)a->host_packet.data+z.count,
        .mass=(const int64_t *)a->host_packet.data+(uint64_t)z.count*2,
        .sums=(const int64_t *)a->host_packet.data+(uint64_t)z.count*3,
        .widths=(const int64_t *)a->host_packet.data+(uint64_t)z.count*3+1,
        /* Original ascontiguousarray retains source strides on unit axes when
         * rows1 already meets contiguity; do not canonicalize unused axes. */
        .value_row_stride=z.rows>1?z.count:z.packet_columns,
        .value_rank_stride=(uint64_t)z.rows*(z.rows>1?z.count:z.packet_columns),
        .integer_row_stride=z.packet_columns,.integer_rank_stride=(uint64_t)z.rows*z.packet_columns,
        .positions=positions,.sampling=*sampling,.min_p=min_p};
    if(z.rows>1)for(uint32_t row=0;row<z.rows;++row)
        memcpy((char *)a->host_values.data+(uint64_t)row*z.count*8,
            (const char *)a->host_packet.data+(uint64_t)row*z.packet_columns*8,(size_t)z.count*8);
    *out=result;return LIE_OK;
invalid:
    if(e)snprintf(e->message,sizeof(e->message),"Invalid original retired nucleus packet view");
    return LIE_INVALID;
}
