/* SPDX-License-Identifier: MIT */
/* Pure C17 planner and checked views for persistent TensorFold graph storage. */
#include "lie/cuda_qwen4exp_graph_storage.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int add_u64(uint64_t a,uint64_t b,uint64_t *out) {
    if(b>UINT64_MAX-a)return 0;
    *out=a+b;return 1;
}
static int align256(uint64_t value,uint64_t *out) {
    if(value>UINT64_MAX-255u)return 0;
    *out=(value+255u)&~UINT64_C(255);return 1;
}
static int valid(const void *p,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return p&&n<=SIZE_MAX&&!(at%alignment)&&n<=UINTPTR_MAX-at;
}
static int overlaps(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&(x<y?y-x<a.bytes:x-y<b.bytes);
}
static int graph_empty(const lie_cuda_qwen4exp_graph_init_options *o) {
    const lie_cuda_span spans[]={o->h,o->pss,o->logits,o->ple_words_host,
        o->inverse_frequency,o->tile_control,o->status_words};
    for(uint32_t i=0;i<sizeof(spans)/sizeof(spans[0]);++i)
        if(spans[i].data||spans[i].bytes)return 0;
    return 1;
}
static int layout_valid(const lie_cuda_qwen4exp_graph_storage_layout *p) {
    if(!p||p->abi_version!=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI||
       p->struct_bytes!=sizeof(*p)||!p->device_bytes||!p->pinned_bytes)
        return 0;
    uint64_t end=0;
    for(uint32_t i=0;i<LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT;++i) {
        uint64_t offset=p->device_offset[i],bytes=p->device_span_bytes[i];
        if(i!=LIE_QWEN4EXP_GRAPH_TILE_CONTROL&&!bytes)return 0;
        if(offset%256u||offset<end||offset>p->device_bytes||
           bytes>p->device_bytes-offset||bytes>UINTPTR_MAX-offset)return 0;
        if(bytes&&!add_u64(offset,bytes,&end))return 0;
        else if(!bytes)end=offset;
    }
    return end==p->device_bytes;
}

lie_status lie_cuda_qwen4exp_graph_storage_layout_make(
    const lie_cuda_qwen4exp_graph_init_sizes *g,uint64_t device_budget,
    uint64_t pinned_budget,lie_cuda_qwen4exp_graph_storage_layout *out,
    lie_error *e) {
    if(!g||!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp graph storage plan input");
    const uint64_t bytes[LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT]={
        g->h_bytes,g->pss_bytes,g->logits_bytes,g->inverse_frequency_bytes,
        g->tile_control_bytes,g->status_words_bytes};
    if(!g->h_bytes||!g->pss_bytes||!g->logits_bytes||
       !g->ple_words_host_bytes||!g->inverse_frequency_bytes||
       !g->status_words_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp graph storage plan has an empty persistent buffer");
    lie_cuda_qwen4exp_graph_storage_layout p={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI,
        .struct_bytes=sizeof(p),.pinned_bytes=g->ple_words_host_bytes};
    uint64_t offset=0;
    for(uint32_t i=0;i<LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT;++i) {
        if(!align256(offset,&offset))
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp graph device arena alignment overflows");
        p.device_offset[i]=offset;p.device_span_bytes[i]=bytes[i];
        if(!add_u64(offset,bytes[i],&offset))
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp graph device arena extent overflows");
    }
    p.device_bytes=offset;
    if(p.device_bytes>SIZE_MAX||p.pinned_bytes>SIZE_MAX||
       p.device_bytes>device_budget||p.pinned_bytes>pinned_budget)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp graph persistent storage exceeds its device or pinned budget");
    *out=p;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_storage_layout_bind(
    const lie_cuda_qwen4exp_graph_storage_layout *p,lie_cuda_span arena,
    lie_cuda_span pinned,lie_cuda_qwen4exp_graph_init_options *options,
    lie_error *e) {
    if(!layout_valid(p)||!options||
       options->abi_version!=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI||
       options->struct_bytes!=sizeof(*options)||
       !valid(arena.data,p->device_bytes,256u)||arena.bytes<p->device_bytes||
       !valid(pinned.data,p->pinned_bytes,2u)||pinned.bytes<p->pinned_bytes||
       overlaps((lie_cuda_span){arena.data,p->device_bytes},
                (lie_cuda_span){pinned.data,p->pinned_bytes})||!graph_empty(options))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp graph storage arena or descriptor destination");
    lie_cuda_qwen4exp_graph_init_options updated=*options;
    lie_cuda_span *views[]={&updated.h,&updated.pss,&updated.logits,
        &updated.inverse_frequency,&updated.tile_control,&updated.status_words};
    for(uint32_t i=0;i<LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT;++i) {
        if(!p->device_span_bytes[i])continue;
        if(p->device_offset[i]>arena.bytes||
           p->device_span_bytes[i]>arena.bytes-p->device_offset[i]||
           p->device_offset[i]>UINTPTR_MAX-(uintptr_t)arena.data)
            return fail(e,LIE_INVALID,"Corrupt Qwen4Exp graph storage device offset");
        *views[i]=(lie_cuda_span){(uint8_t *)arena.data+
            (size_t)p->device_offset[i],p->device_span_bytes[i]};
    }
    updated.ple_words_host=(lie_cuda_span){pinned.data,p->pinned_bytes};
    *options=updated;
    return LIE_OK;
}
