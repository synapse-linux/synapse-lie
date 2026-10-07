/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 cuda.sampling._shares one_rank, unmapped control. */
#include "cuda_nucleus_shares_internal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    if(!n)return !s.data && !s.bytes;
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
void lie_cuda_nucleus_shares_parts_init(const lie_cuda_nucleus_shares_args *a,
    const lie_cuda_nucleus_shares_sizes *z,lie_cuda_nucleus_shares_parts *p) {
    memset(p,0,sizeof(*p));const lie_cuda_topk_args *t=&a->ordered.selection;
    const uint32_t ops[]={LIE_POINT_ADD_I64_SCALAR,LIE_POINT_FILL_F64,LIE_POINT_FILL_I64,LIE_POINT_FILL_I64};
    for(uint32_t i=0;i<4;++i)p->points[i]=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(p->points[i]),
        .op=ops[i],.rows=z->rows,.columns=i?z->pad:z->k,.stream=t->stream,.guard=t->guard,
        .input=i?(lie_cuda_span){0}:t->indices,.output=i?a->padding:a->ids,
        .scalar=i==1?-INFINITY:0.0,.integer=i==0?a->offset:(i==2?-1:0)};
    p->gather=(lie_cuda_gather_args){.abi_version=1,.struct_bytes=sizeof(p->gather),.rows=z->rows,
        .source_columns=z->width,.columns=z->k,.stream=t->stream,.input=a->mass,
        .indices=t->indices,.output=a->kept,.guard=t->guard};
    p->sum=(lie_cuda_reduce_args){.abi_version=1,.struct_bytes=sizeof(p->sum),.op=LIE_CUDA_REDUCE_SUM_I64,
        .rows=z->rows,.columns=z->width,.device=a->reduce_device,.stream=t->stream,
        .input=a->mass,.values=a->sums,.scratch=a->reduce_scratch,.guard=t->guard};
    const lie_cuda_span first[]={t->values,a->ids,a->kept},padded[]={a->padded_values,a->padded_ids,a->padded_kept};
    for(uint32_t i=0;i<3;++i) {
        p->inputs[i][0]=(lie_cuda_cat_input){.data=first[i],.rows=z->rows,.columns=z->k};
        p->inputs[i][1]=(lie_cuda_cat_input){.data=a->padding,.rows=z->rows,.columns=z->pad};
        p->cats[i]=(lie_cuda_cat_args){.abi_version=1,.struct_bytes=sizeof(p->cats[i]),.scalar_bytes=8,
            .dimension=1,.count=2,.multiprocessors=t->device.multiprocessors,.inputs=p->inputs[i],
            .stream=t->stream,.output=padded[i],.guard=t->guard};
    }
    for(uint32_t i=0;i<3;++i)p->inputs[3][i]=(lie_cuda_cat_input){.data=z->pad?padded[i]:first[i],.rows=z->rows,.columns=z->count};
    p->inputs[3][3]=(lie_cuda_cat_input){.data=a->sums,.rows=z->rows,.columns=1};
    p->inputs[3][4]=(lie_cuda_cat_input){.data=a->shard,.rows=z->rows,.columns=1,.row_broadcast=1};
    p->cats[3]=(lie_cuda_cat_args){.abi_version=1,.struct_bytes=sizeof(p->cats[3]),.scalar_bytes=8,
        .dimension=1,.count=5,.multiprocessors=t->device.multiprocessors,.inputs=p->inputs[3],
        .stream=t->stream,.output=a->packet,.guard=t->guard};
}
void lie_cuda_nucleus_shares_loans(const lie_cuda_nucleus_shares_args *a,
    const lie_cuda_nucleus_shares_sizes *sizes,lie_cuda_span out[26],uint64_t used[26]) {
    lie_cuda_nucleus_shares_sizes z=*sizes;
    const lie_cuda_topk_args *t=&a->ordered.selection;const lie_cuda_sort_args *s=&a->ordered.sort;
    lie_cuda_span loans[]={t->input,t->values,t->indices,t->scratch,t->scan_scratch,t->guard,
        s->values,s->indices,s->scratch,s->primary_scratch,s->segment_scratch,a->ordered.gathered_indices,
        a->mass,a->ids,a->kept,a->padding,a->padded_values,a->padded_ids,a->padded_kept,
        a->sums,a->reduce_scratch,a->shard,a->host_shard,a->packet,a->host_packet,a->host_values};
    uint64_t bytes[]={z.ordered.selection.input_bytes,z.ordered.selection.values_bytes,z.ordered.selection.indices_bytes,
        z.ordered.selection.scratch_bytes,z.ordered.selection.multiblock?(t->scan.bytes?t->scan.bytes:1):0,4,
        s->mode?z.ordered.sort.values_bytes:0,s->mode?z.ordered.sort.indices_bytes:0,z.ordered.sort.scratch_bytes,
        s->mode?(s->sdk.primary_bytes?s->sdk.primary_bytes:1):0,
        z.ordered.sort.kind==LIE_CUDA_SORT_FULL_SEGMENTS?(s->sdk.segment_bytes?s->sdk.segment_bytes:1):0,
        z.ordered.gather.output_bytes,z.gather.input_bytes,z.points[0].output_bytes,z.gather.output_bytes,
        z.pad?z.points[1].output_bytes:0,z.pad?z.value_bytes:0,z.pad?z.value_bytes:0,z.pad?z.value_bytes:0,
        z.sum.values_bytes,z.sum.scratch_bytes,8,8,z.packet_bytes,z.packet_bytes,z.rows>1?z.value_bytes:0};
    memcpy(out,loans,sizeof(loans));memcpy(used,bytes,sizeof(bytes));
}
lie_status lie_cuda_nucleus_shares_validate(const lie_cuda_nucleus_shares_args *a,
    lie_cuda_nucleus_shares_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->count ||
        a->ordered.scalar_bytes!=8 || a->ordered.selection.largest!=1 ||
        a->reduce_device.multiprocessors!=a->ordered.selection.device.multiprocessors)
        return fail(e,"Invalid original nucleus shares ABI, dtype, direction or device");
    lie_cuda_nucleus_shares_sizes z={.rows=a->ordered.selection.rows,.width=a->ordered.selection.columns,
        .k=a->ordered.selection.k,.count=a->count};
    if(z.k!=(z.count<z.width?z.count:z.width) || (uint64_t)z.count*3+2>UINT32_MAX)
        return fail(e,"Invalid original nucleus shares shortlist or packed shape");
    z.pad=z.count-z.k;z.packet_columns=z.count*3+2;
    z.packet_bytes=(uint64_t)z.rows*z.packet_columns*8;z.value_bytes=(uint64_t)z.rows*z.count*8;
    lie_status status=lie_cuda_topk_order_validate(&a->ordered,&z.ordered,e);if(status!=LIE_OK)return status;
    status=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_SUM_I64,z.rows,z.width,&a->reduce_device,&z.sum,e);
    if(status!=LIE_OK)return status;
    lie_cuda_nucleus_shares_parts p;lie_cuda_nucleus_shares_parts_init(a,&z,&p);
    for(uint32_t i=0;i<(z.pad?4u:1u);++i) {
        status=lie_cuda_pointwise_validate(&p.points[i],&z.points[i],e);if(status!=LIE_OK)return status;
    }
    status=lie_cuda_gather_i64_validate(&p.gather,&z.gather,e);if(status!=LIE_OK)return status;
    status=lie_cuda_reduce_validate(&p.sum,&z.sum,e);if(status!=LIE_OK)return status;
    if(z.pad)for(uint32_t i=0;i<3;++i) {
        status=lie_cuda_cat_validate(&p.cats[i],&z.cats[i],e);if(status!=LIE_OK)return status;
    }
    status=lie_cuda_cat_validate(&p.cats[3],&z.cats[3],e);if(status!=LIE_OK)return status;
    lie_cuda_span loans[26];uint64_t bytes[26];lie_cuda_nucleus_shares_loans(a,&z,loans,bytes);
    /* Existing top-k's intentional inplace fields refer to its first loans,
     * so their consumed extents above are0; they must not be required empty. */
    for(uint32_t i=12;i<26;++i)if(!span(loans[i],bytes[i],8))
        return fail(e,"Invalid original nucleus shares cross-stage loan");
    for(uint32_t i=0;i<26;++i)for(uint32_t j=i+1;j<26;++j)if(bytes[i] && bytes[j]) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping original nucleus shares lifetime loans");
    }
    *out=z;return LIE_OK;
}
