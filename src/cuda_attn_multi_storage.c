/* SPDX-License-Identifier: MIT */
/* Original attn_multi stage order with actual per-stream storage loans.
 * Numerical bodies remain attributed in kernels/cuda; ownership is C17. */
#include "cuda_attn_multi_internal.h"

static lie_status run(const lie_cuda_attn_multi_storage *s,lie_cuda_span guard,lie_error *e) {
    lie_status st=guard.data?lie_cuda_attn_multi_storage_guard_validate(s,guard,e):lie_cuda_attn_multi_storage_validate(s,e);
    if(st!=LIE_OK)return st;
    const lie_cuda_attn_multi_args *a=s->args;
    st=lie_cuda_attn_prep_multi_storage_enqueue(s,guard,e);if(st!=LIE_OK)return st;
    st=lie_cuda_qsa_pool_multi_storage_enqueue(s,e);if(st!=LIE_OK)return st;
    const lie_row_tables_segment *segments=a->tables.segments.data;
    const uint32_t *capacities=s->capacities.data;
    for(uint32_t i=0;i<a->tables.streams;++i) {
        if((segments[i].first+segments[i].rows)/4<=512)continue;
        lie_cuda_attn_prep_args p;lie_cuda_qsa_score_args q;lie_cuda_qsa_select_args k;lie_cuda_attention_args t;
        lie_cuda_attn_multi_storage_views(s,i,&p,&q,&k,&t);
        st=lie_cuda_qsa_rows_storage_guarded_enqueue(&q,capacities[i],p.status,e);if(st!=LIE_OK)return st;
        st=lie_cuda_qsa_select_guarded_enqueue(&k,q.pool_status,q.row_status,e);if(st!=LIE_OK)return st;
    }
    return lie_cuda_attention_multi_storage_enqueue(s,e);
}
lie_status lie_cuda_attn_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_error *e) { return run(s,(lie_cuda_span){0},e); }
lie_status lie_cuda_attn_multi_storage_guard_enqueue(const lie_cuda_attn_multi_storage *s,lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_multi_storage_guard_validate(s,guard,e);return st==LIE_OK?run(s,guard,e):st;
}
