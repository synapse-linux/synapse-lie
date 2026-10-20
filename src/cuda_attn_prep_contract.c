/* SPDX-License-Identifier: MIT */
#include "lie/cuda_attn_prep.h"
#include "cuda_guard.h"
#include <math.h>
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_attn_prep_layout(const lie_cuda_attn_prep_args *a,lie_cuda_attn_prep_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_ATTN_PREP_ABI || a->struct_bytes!=sizeof(*a) ||
        !a->rows || a->rows>65535 || !a->capacity || a->capacity>LIE_CUDA_CACHE_PHYSICAL_MAX || a->context<a->rows || a->context>a->capacity ||
        (a->bits!=0 && a->bits!=4 && a->bits!=8) || a->rope_mode>2 || a->section_h>11 || a->section_w>11 ||
        !isfinite(a->epsilon) || a->epsilon<1e-20f || a->epsilon>1.0f)
        return bad(e,"Invalid attention preparation ABI, geometry or normalization");
    uint64_t kv=(uint64_t)a->capacity*2*256*(a->bits?a->bits:16)/8,scale=a->bits?(uint64_t)a->capacity*2*8*2:0;
    *s=(lie_cuda_attn_prep_sizes){.position=4,.projected=(uint64_t)a->rows*13952*2,.q_scale=256*4,.k_scale=256*4,.i_scale=128*4,.inv_freq=32*4,
        .rope=a->rope_mode==2?(uint64_t)a->capacity*3*4:0,.delta=a->rope_mode==1?4:0,
        .q=(uint64_t)a->rows*24*256*2,.k=kv,.v=kv,.k_scales=scale,.v_scales=scale,
        .iq=(uint64_t)a->rows*4*128*2,.index_keys=(uint64_t)a->capacity*128*2,.status=4};return LIE_OK;
}
static lie_status validate(const lie_cuda_attn_prep_args *a,lie_cuda_attn_prep_sizes *s,const lie_cuda_span *guard,lie_error *e) {
    lie_status st=lie_cuda_attn_prep_layout(a,s,e);if (st!=LIE_OK) return st;
    if (!a->stream) return bad(e,"Missing attention preparation stream");
    const lie_cuda_span spans[]={a->position,a->projected,a->q_scale,a->k_scale,a->i_scale,a->inv_freq,a->rope,a->delta,a->q,a->k,a->v,a->k_scales,a->v_scales,a->iq,a->index_keys,a->status};
    const uint64_t bytes[]={s->position,s->projected,s->q_scale,s->k_scale,s->i_scale,s->inv_freq,s->rope,s->delta,s->q,s->k,s->v,s->k_scales,s->v_scales,s->iq,s->index_keys,s->status};
    for (unsigned i=0;i<16;++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if (!bytes[i]) {
            if (p || spans[i].bytes) {
                if (e) snprintf(e->message,sizeof(e->message),"Unused attention preparation span %u must be empty",i);
                return LIE_INVALID;
            }
            continue;
        }
        if (!p || p%4 || bytes[i]>spans[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-p) return bad(e,"Invalid attention preparation span");
        for (unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)spans[j].data;if (bytes[j] && p<q+bytes[j] && q<p+bytes[i]) return bad(e,"Attention preparation spans overlap"); }
    }
    return guard?lie_cuda_guard_spans(*guard,spans,bytes,16,e):LIE_OK;
}
lie_status lie_cuda_attn_prep_validate(const lie_cuda_attn_prep_args *a,lie_cuda_attn_prep_sizes *s,lie_error *e) { return validate(a,s,NULL,e); }
lie_status lie_cuda_attn_prep_guard_validate(const lie_cuda_attn_prep_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_attn_prep_sizes s;return validate(a,&s,&guard,e);
}
