/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_embedding.h"
#include <stdint.h>
#include <stdio.h>

enum { HIDDEN=2560u,STREAMS=4u,MAX_ROWS=65535u,MAX_VOCAB=1048576u };

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int multiply(uint64_t a,uint64_t b,uint64_t *out) {
    if(a&&b>UINT64_MAX/a)return 0;
    *out=a*b;return 1;
}
static int view_layout(const lie_cuda_qwen4exp_tensor_view *v,uint32_t vocabulary,
                       uint32_t hidden,uint64_t *row_bytes,unsigned *alignment) {
    if(!v||!v->encoded.data||v->rank!=2||v->dimensions[0]!=hidden||
       v->dimensions[1]!=vocabulary)return 0;
    switch(v->type) {
        case LIE_GGUF_Q8_0:
            if(hidden%32u)return 0;
            *row_bytes=(uint64_t)(hidden/32u)*34u;*alignment=2u;return 1;
        case LIE_GGUF_F16:
        case LIE_GGUF_BF16:
            *row_bytes=(uint64_t)hidden*2u;*alignment=2u;return 1;
        case LIE_GGUF_F32:
            *row_bytes=(uint64_t)hidden*4u;*alignment=4u;return 1;
        default:return 0;
    }
}
static int span_valid(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%alignment==0&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int empty(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}

lie_status lie_cuda_qwen4exp_embedding_plan(
    const lie_cuda_qwen4exp_embedding_args *a,
    lie_cuda_qwen4exp_embedding_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI||
       a->struct_bytes!=sizeof(*a)||!a->rows||a->rows>MAX_ROWS||
       !a->vocabulary||a->vocabulary>MAX_VOCAB||a->hidden!=HIDDEN||
       a->copies!=STREAMS||!a->stream)
        return invalid(e,"Invalid Qwen4Exp embedding profile or launch geometry");
    uint64_t row_bytes,table_bytes,ids_bytes,output_bytes;unsigned alignment;
    if(!view_layout(&a->table,a->vocabulary,a->hidden,&row_bytes,&alignment)||
       !multiply(row_bytes,a->vocabulary,&table_bytes)||
       !multiply(a->rows,sizeof(int32_t),&ids_bytes)||
       !multiply(a->rows,(uint64_t)a->copies*a->hidden*2u,&output_bytes))
        return invalid(e,"Unsupported Qwen4Exp embedding source encoding or extent overflow");
    *out=(lie_cuda_qwen4exp_embedding_sizes){.table_bytes=table_bytes,
        .row_bytes=row_bytes,.ids_bytes=ids_bytes,.output_bytes=output_bytes,
        .status_bytes=sizeof(uint32_t)};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_embedding_validate(
    const lie_cuda_qwen4exp_embedding_args *a,
    lie_cuda_qwen4exp_embedding_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_embedding_sizes z;
    lie_status s=lie_cuda_qwen4exp_embedding_plan(a,&z,e);if(s!=LIE_OK)return s;
    unsigned table_alignment=a->table.type==LIE_GGUF_F32?4u:2u;
    if(!span_valid(a->table.encoded,z.table_bytes,table_alignment)||
       !span_valid(a->ids,z.ids_bytes,4u)||
       !span_valid(a->output,z.output_bytes,16u)||
       !span_valid(a->status,z.status_bytes,4u)||
       (a->upstream_status.data?
           !span_valid(a->upstream_status,4u,4u):!empty(a->upstream_status)))
        return invalid(e,"Invalid Qwen4Exp embedding table, input, output or status span");
    const lie_cuda_span spans[]={a->table.encoded,a->ids,a->output,a->status,a->upstream_status};
    const uint64_t bytes[]={z.table_bytes,z.ids_bytes,z.output_bytes,z.status_bytes,
        a->upstream_status.data?4u:0u};
    for(unsigned i=0;i<5;++i)for(unsigned j=0;j<i;++j)
        if(overlaps(spans[i],bytes[i],spans[j],bytes[j]))
            return invalid(e,"Qwen4Exp embedding operands and outputs overlap");
    *out=z;return LIE_OK;
}
