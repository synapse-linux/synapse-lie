/* SPDX-License-Identifier: MIT */
#include "lie/cuda_topk_order.h"
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int same(lie_cuda_span x,lie_cuda_span y) {return x.data==y.data && x.bytes==y.bytes;}
static lie_status validate(const lie_cuda_topk_order_args *a,uint32_t integer,
    lie_cuda_topk_order_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       (a->scalar_bytes!=4 && a->scalar_bytes!=8) || (integer && a->scalar_bytes!=8))return fail(e,"Invalid ordered CUDA top-k ABI or dtype");
    lie_cuda_topk_order_sizes z={0};
    const lie_cuda_topk_args *k=&a->selection;const lie_cuda_sort_args *s=&a->sort;
    lie_status r=integer?lie_cuda_topk_i64_validate(k,&z.selection,e):a->scalar_bytes==4?lie_cuda_topk_validate(k,&z.selection,e):lie_cuda_topk_f64_validate(k,&z.selection,e);
    if(r!=LIE_OK)return r;
    r=integer?lie_cuda_sort_i64_validate(s,&z.sort,e):lie_cuda_sort_validate(s,&z.sort,e);if(r!=LIE_OK)return r;
    if(s->rows!=k->rows || s->columns!=k->k || s->scalar_bytes!=a->scalar_bytes ||
       s->descending!=k->largest || s->mode!=(uint32_t)(k->k>4096) || s->stream!=k->stream ||
       !same(s->guard,k->guard))return fail(e,"Mismatched ordered CUDA top-k component binding");
    if(z.selection.multiblock && k->scan.cub_version!=s->sdk.cub_version)
        return fail(e,"Mismatched ordered CUDA top-k SDK versions");
    if(!s->mode) {
        if(!same(s->values,k->values) || !same(s->indices,k->indices) ||
           a->gathered_indices.data || a->gathered_indices.bytes)
            return fail(e,"Invalid inplace ordered CUDA top-k binding");
    } else {
        if(!same(s->input,k->values))return fail(e,"Invalid backup-sort input binding");
        lie_cuda_gather_args gather={.abi_version=1,.struct_bytes=sizeof(gather),.rows=k->rows,
            .source_columns=k->k,.columns=k->k,.stream=k->stream,
            .input=k->indices,.indices=s->indices,.output=a->gathered_indices,.guard=k->guard};
        r=lie_cuda_gather_i64_validate(&gather,&z.gather,e);if(r!=LIE_OK)return r;
    }
    /* Producer/consumer loans above intentionally alias. Check each distinct
     * consumed loan across all components, including selection input/scratch
     * versus backup-sort outputs/CUB storage and the gathered private IDs. */
    lie_cuda_span spans[]={k->input,k->values,k->indices,k->scratch,k->scan_scratch,k->guard,
        s->values,s->indices,s->scratch,s->primary_scratch,s->segment_scratch,a->gathered_indices};
    uint64_t bytes[]={z.selection.input_bytes,z.selection.values_bytes,z.selection.indices_bytes,
        z.selection.scratch_bytes,z.selection.multiblock?(k->scan.bytes?k->scan.bytes:1):0,4,
        s->mode?z.sort.values_bytes:0,s->mode?z.sort.indices_bytes:0,z.sort.scratch_bytes,
        s->mode?(s->sdk.primary_bytes?s->sdk.primary_bytes:1):0,
        z.sort.kind==LIE_CUDA_SORT_FULL_SEGMENTS?(s->sdk.segment_bytes?s->sdk.segment_bytes:1):0,
        z.gather.output_bytes};
    for(uint32_t i=0;i<12;++i)for(uint32_t j=i+1;j<12;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping ordered CUDA top-k component loans");
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_topk_order_validate(const lie_cuda_topk_order_args *a,lie_cuda_topk_order_sizes *out,lie_error *e) {return validate(a,0,out,e);}
lie_status lie_cuda_topk_order_i64_validate(const lie_cuda_topk_order_args *a,lie_cuda_topk_order_sizes *out,lie_error *e) {return validate(a,1,out,e);}
