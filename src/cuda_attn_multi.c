/* SPDX-License-Identifier: MIT */
#include "cuda_attn_multi_internal.h"

static lie_status run(const lie_cuda_attn_multi_args *a,lie_cuda_span g,lie_error *e) {
    lie_status st=g.data?lie_cuda_attn_multi_guard_validate(a,g,e):lie_cuda_attn_multi_validate(a,e);
    if(st!=LIE_OK)return st;
    st=lie_cuda_attn_prep_multi_enqueue(a,g,e);if(st!=LIE_OK)return st;
    st=lie_cuda_qsa_pool_multi_enqueue(a,e);if(st!=LIE_OK)return st;
    const lie_row_tables_segment *v=a->tables.segments.data;
    for(uint32_t s=0;s<a->tables.streams;++s) {
        if((v[s].first+v[s].rows)/4<=512)continue;
        lie_cuda_attn_prep_args p;lie_cuda_qsa_score_args q;lie_cuda_qsa_select_args k;lie_cuda_attention_args t;
        lie_cuda_attn_multi_views(a,s,&p,&q,&k,&t);
        st=lie_cuda_qsa_rows_guarded_enqueue(&q,p.status,e);if(st!=LIE_OK)return st;
        st=lie_cuda_qsa_select_guarded_enqueue(&k,q.pool_status,q.row_status,e);if(st!=LIE_OK)return st;
    }
    return lie_cuda_attention_multi_enqueue(a,e);
}
lie_status lie_cuda_attn_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_error *e) { return run(a,(lie_cuda_span){0},e); }
lie_status lie_cuda_attn_multi_guard_enqueue(const lie_cuda_attn_multi_args *a,lie_cuda_span g,lie_error *e) {
    lie_status st=lie_cuda_attn_multi_guard_validate(a,g,e);return st==LIE_OK?run(a,g,e):st;
}
