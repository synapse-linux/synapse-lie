/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qsa_score.h"
#include <math.h>
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_qsa_score_storage_layout(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_QSA_SCORE_ABI || a->struct_bytes!=sizeof(*a) ||
        !a->rows || a->rows>65535 || !a->capacity || a->capacity>LIE_CUDA_CACHE_PHYSICAL_MAX || a->context<a->rows || a->context>a->capacity ||
        !cache_capacity || cache_capacity>a->capacity || a->context>cache_capacity ||
        !a->budget || a->budget>65536 || a->budget%4 || a->rope_mode>LIE_QSA_ROPE_AXES ||
        a->section_h>11 || a->section_w>11 || !isfinite(a->epsilon) || a->epsilon<1e-20f || a->epsilon>1.0f)
        return bad(e,"Invalid QSA score ABI, context, geometry or normalization");
    uint32_t blocks=(a->capacity+3)/4;
    *s=(lie_cuda_qsa_score_sizes){.blocks=blocks,.launch_blocks=(a->context+3)/4,
        .position=4,.keys=(uint64_t)cache_capacity*128*2,.pooled=(uint64_t)((cache_capacity+3)/4)*128*2,.queries=(uint64_t)a->rows*4*128*2,
        .scale=128*4,.inv_freq=32*4,.rope=a->rope_mode==LIE_QSA_ROPE_AXES?(uint64_t)cache_capacity*3*4:0,
        .delta=a->rope_mode==LIE_QSA_ROPE_OFFSET?4:0,.scores=(uint64_t)a->rows*blocks*4,.pool_status=4,.row_status=(uint64_t)a->rows*4};
    return LIE_OK;
}
lie_status lie_cuda_qsa_score_layout(const lie_cuda_qsa_score_args *a,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    return lie_cuda_qsa_score_storage_layout(a,a?a->capacity:0,s,e);
}
lie_status lie_cuda_qsa_pool_storage_layout(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_storage_layout(a,cache_capacity,s,e);if(st!=LIE_OK)return st;
    s->queries=s->scores=s->row_status=0;return LIE_OK;
}
lie_status lie_cuda_qsa_pool_layout(const lie_cuda_qsa_score_args *a,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    return lie_cuda_qsa_pool_storage_layout(a,a?a->capacity:0,s,e);
}
static lie_status spans_validate(const lie_cuda_qsa_score_args *a,const lie_cuda_qsa_score_sizes *s,lie_error *e) {
    if (!a->stream) return bad(e,"Missing QSA score stream");
    const lie_cuda_span spans[]={a->position,a->keys,a->pooled,a->queries,a->scale,a->inv_freq,a->rope,a->delta,a->scores,a->pool_status,a->row_status};
    const uint64_t bytes[]={s->position,s->keys,s->pooled,s->queries,s->scale,s->inv_freq,s->rope,s->delta,s->scores,s->pool_status,s->row_status};
    for (unsigned i=0;i<11;++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if (!bytes[i]) { if (p || spans[i].bytes) return bad(e,i==6 || i==7?"Unused QSA rotary span must be empty":"Unused QSA stage span must be empty");continue; }
        if (!p || p%4 || bytes[i]>spans[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-p) return bad(e,"Invalid QSA score span");
        for (unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)spans[j].data;if (bytes[j] && p<q+bytes[j] && q<p+bytes[i]) return bad(e,"QSA score spans overlap"); }
    }
    return LIE_OK;
}
lie_status lie_cuda_qsa_score_validate(const lie_cuda_qsa_score_args *a,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_layout(a,s,e);return st==LIE_OK?spans_validate(a,s,e):st;
}
lie_status lie_cuda_qsa_pool_validate(const lie_cuda_qsa_score_args *a,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_qsa_pool_layout(a,s,e);return st==LIE_OK?spans_validate(a,s,e):st;
}
lie_status lie_cuda_qsa_score_storage_validate(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_qsa_score_storage_layout(a,cache_capacity,s,e);return st==LIE_OK?spans_validate(a,s,e):st;
}
lie_status lie_cuda_qsa_pool_storage_validate(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_qsa_score_sizes *s,lie_error *e) {
    lie_status st=lie_cuda_qsa_pool_storage_layout(a,cache_capacity,s,e);return st==LIE_OK?spans_validate(a,s,e):st;
}

static lie_status guard_validate(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_span guard,int pool,lie_error *e) {
    lie_cuda_qsa_score_sizes s;lie_status st=pool?lie_cuda_qsa_pool_storage_validate(a,cache_capacity,&s,e):lie_cuda_qsa_score_storage_validate(a,cache_capacity,&s,e);if (st!=LIE_OK) return st;
    uintptr_t p=(uintptr_t)guard.data;
    if (!p || p%4 || guard.bytes<4 || p>UINTPTR_MAX-4) return bad(e,"Invalid QSA scoring upstream status span");
    const lie_cuda_span spans[]={a->position,a->keys,a->pooled,a->queries,a->scale,a->inv_freq,a->rope,a->delta,a->scores,a->pool_status,a->row_status};
    const uint64_t bytes[]={s.position,s.keys,s.pooled,s.queries,s.scale,s.inv_freq,s.rope,s.delta,s.scores,s.pool_status,s.row_status};
    for (unsigned i=0;i<11;++i) { uintptr_t q=(uintptr_t)spans[i].data;if (bytes[i] && p<q+bytes[i] && q<p+4) return bad(e,"QSA scoring upstream status overlaps"); }
    return LIE_OK;
}
lie_status lie_cuda_qsa_score_guard_validate(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) { return guard_validate(a,a?a->capacity:0,guard,0,e); }
lie_status lie_cuda_qsa_pool_guard_validate(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) { return guard_validate(a,a?a->capacity:0,guard,1,e); }
lie_status lie_cuda_qsa_score_storage_guard_validate(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_span guard,lie_error *e) { return guard_validate(a,cache_capacity,guard,0,e); }
lie_status lie_cuda_qsa_pool_storage_guard_validate(const lie_cuda_qsa_score_args *a,uint32_t cache_capacity,lie_cuda_span guard,lie_error *e) { return guard_validate(a,cache_capacity,guard,1,e); }
