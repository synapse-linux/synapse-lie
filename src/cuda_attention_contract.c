/* SPDX-License-Identifier: MIT */
#include "lie/cuda_attention.h"
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static lie_status spans(const lie_cuda_span *p,const uint64_t *n,
    const char *const *names,unsigned count,lie_error *e) {
    for (unsigned i=0;i<count;++i) {
        uintptr_t at=(uintptr_t)p[i].data;
        if (!n[i]) {
            if (at || p[i].bytes) {
                if(e)snprintf(e->message,sizeof(e->message),
                    "Unused attention span '%s' must be empty: pointer=%p capacity=%llu",
                    names[i],p[i].data,(unsigned long long)p[i].bytes);
                return LIE_INVALID;
            }
            continue;
        }
        if (!at || at%4 || n[i]>p[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-at) {
            if(e)snprintf(e->message,sizeof(e->message),
                "Invalid attention span '%s': pointer=%p capacity=%llu required=%llu alignment=4",
                names[i],p[i].data,(unsigned long long)p[i].bytes,
                (unsigned long long)n[i]);
            return LIE_INVALID;
        }
        for (unsigned j=0;j<i;++j) { uintptr_t other=(uintptr_t)p[j].data;if (n[j] && at<other+n[j] && other<at+n[i]) return bad(e,"Attention spans overlap"); }
    }
    return LIE_OK;
}
static lie_status layout(const lie_cuda_attention_args *a,uint32_t cache_capacity,int compact,lie_cuda_attention_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_ATTENTION_ABI || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535 ||
        !a->capacity || a->capacity>LIE_CUDA_CACHE_PHYSICAL_MAX || a->context<a->rows || a->context>a->capacity ||
        !cache_capacity || cache_capacity>a->capacity || a->context>cache_capacity || (a->bits!=0 && a->bits!=4 && a->bits!=8))
        return bad(e,"Invalid attention ABI, geometry or cache dtype");
    uint64_t r=a->rows,kv=(uint64_t)cache_capacity*512*(a->bits?a->bits:16)/8,sc=a->bits?(uint64_t)cache_capacity*32:0;
    uint64_t nch=compact?((a->capacity<2051?a->capacity:2051)+511)/512:5;
    *s=(lie_cuda_attention_sizes){.position=4,.q=r*6144*2,.k=kv,.v=kv,.k_scales=sc,.v_scales=sc,.ids=r*2052*4,.counts=r*4,.sparse=r*4,
        .prep_status=4,.selection_status=r*4,.partial_o=r*nch*6144*4,.partial_m=r*nch*24*4,.partial_l=r*nch*24*4,
        .out=r*6144*2,.plan_status=r*4,.chunk_status=r*4,.status=4};return LIE_OK;
}
lie_status lie_cuda_attention_layout(const lie_cuda_attention_args *a,lie_cuda_attention_sizes *s,lie_error *e) { return layout(a,a?a->capacity:0,0,s,e); }
lie_status lie_cuda_attention_storage_layout(const lie_cuda_attention_args *a,uint32_t capacity,lie_cuda_attention_sizes *s,lie_error *e) { return layout(a,capacity,1,s,e); }
static lie_status validate(const lie_cuda_attention_args *a,uint32_t capacity,int compact,lie_cuda_attention_sizes *s,lie_error *e) {
    lie_status st=layout(a,capacity,compact,s,e);if (st!=LIE_OK) return st;
    if (!a->stream) return bad(e,"Missing attention stream");
    const lie_cuda_span p[]={a->position,a->q,a->k,a->v,a->k_scales,a->v_scales,a->ids,a->counts,a->sparse,a->prep_status,a->selection_status,
        a->partial_o,a->partial_m,a->partial_l,a->out,a->plan_status,a->chunk_status,a->status};
    const uint64_t n[]={s->position,s->q,s->k,s->v,s->k_scales,s->v_scales,s->ids,s->counts,s->sparse,s->prep_status,s->selection_status,
        s->partial_o,s->partial_m,s->partial_l,s->out,s->plan_status,s->chunk_status,s->status};
    static const char *const names[]={"position","q","k","v","k_scales","v_scales",
        "ids","counts","sparse","prep_status","selection_status","partial_o",
        "partial_m","partial_l","out","plan_status","chunk_status","status"};
    return spans(p,n,names,18,e);
}
lie_status lie_cuda_attention_validate(const lie_cuda_attention_args *a,lie_cuda_attention_sizes *s,lie_error *e) { return validate(a,a?a->capacity:0,0,s,e); }
lie_status lie_cuda_attention_storage_validate(const lie_cuda_attention_args *a,uint32_t capacity,lie_cuda_attention_sizes *s,lie_error *e) { return validate(a,capacity,1,s,e); }
lie_status lie_cuda_attn_gate_layout(const lie_cuda_attn_gate_args *a,lie_cuda_attn_gate_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_ATTN_GATE_ABI || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535)
        return bad(e,"Invalid attention gate ABI or rows");
    uint64_t r=a->rows;*s=(lie_cuda_attn_gate_sizes){.input=r*6144*2,.projected=r*13952*2,.upstream_status=4,.out=r*6144*2,.sums=r*192*4,.status=4};return LIE_OK;
}
lie_status lie_cuda_attn_gate_validate(const lie_cuda_attn_gate_args *a,lie_cuda_attn_gate_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_attn_gate_layout(a,s,e);if (st!=LIE_OK) return st;
    if (!a->stream) return bad(e,"Missing attention gate stream");
    const lie_cuda_span p[]={a->input,a->projected,a->upstream_status,a->out,a->sums,a->status};
    const uint64_t n[]={s->input,s->projected,s->upstream_status,s->out,s->sums,s->status};
    static const char *const names[]={"gate.input","gate.projected","gate.upstream_status",
        "gate.out","gate.sums","gate.status"};
    return spans(p,n,names,6,e);
}
lie_status lie_cuda_attn_gate_serial_attention_validate(const lie_cuda_attn_gate_args *a,lie_cuda_span attention_status,lie_cuda_attn_gate_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_attn_gate_layout(a,s,e);if(st!=LIE_OK)return st;
    if(a->rows!=1 || !a->stream)return bad(e,"Serial attention gate requires one row and stream");
    const lie_cuda_span p[]={a->input,a->projected,a->upstream_status,a->out,a->sums,a->status,attention_status};
    const uint64_t n[]={s->input,s->projected,s->upstream_status,s->out,s->sums,s->status,4};
    static const char *const names[]={"gate.input","gate.projected","gate.upstream_status",
        "gate.out","gate.sums","gate.status","attention.status"};
    return spans(p,n,names,7,e);
}
