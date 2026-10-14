/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_output_projection.h"

static lie_cuda_span rows(lie_cuda_span p,uint32_t at,uint32_t n,uint64_t stride) {
    return (lie_cuda_span){(char*)p.data+(uint64_t)at*stride,(uint64_t)n*stride};
}
lie_status lie_cuda_attn_block_prefill_storage_enqueue_summed(const lie_cuda_attn_block_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_block_prefill_storage_validate(a,capacity,guard,e);if(st!=LIE_OK)return st;
    st=guard.data?lie_cuda_qmm_guarded_enqueue_summed(&a->input,guard,e):lie_cuda_qmm_enqueue_summed(&a->input,e);if(st!=LIE_OK)return st;
    lie_cuda_attn_prep_args prep=a->prep;prep.capacity=capacity;
    st=guard.data?lie_cuda_attn_prep_guard_enqueue(&prep,guard,e):lie_cuda_attn_prep_enqueue(&prep,e);if(st!=LIE_OK)return st;
    int qsa=a->prep.capacity>2048;
    if(qsa) {
        lie_cuda_qsa_score_args pool=a->index;pool.rows=a->prep.rows;pool.position=a->prep.position;
        pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
        st=lie_cuda_qsa_pool_storage_guarded_enqueue(&pool,capacity,a->prep.status,e);
    } else st=lie_cuda_attn_prefill_dense_reset_enqueue(a,e);
    if(st!=LIE_OK)return st;
    uint32_t previous=0;lie_cuda_span sticky={(char*)a->tile_control.data+4,4};
    for(uint32_t at=0;at<a->prep.rows;) {
        uint32_t n=a->prep.rows-at;if(n>a->tile_rows)n=a->tile_rows;
        st=lie_cuda_attn_tile_control(a,at,previous,0,e);if(st!=LIE_OK)return st;
        uint32_t end=a->prep.context-a->prep.rows+at+n;
        if(qsa) {
            lie_cuda_qsa_score_args q=a->index;q.rows=n;q.context=end;q.queries=rows(a->prep.iq,at,n,1024);
            lie_cuda_qsa_select_args k=a->selection;k.rows=n;k.context=end;
            st=lie_cuda_qsa_rows_storage_guarded_enqueue(&q,capacity,sticky,e);if(st!=LIE_OK)return st;
            st=lie_cuda_qsa_select_guarded_enqueue(&k,q.pool_status,q.row_status,e);if(st!=LIE_OK)return st;
        }
        lie_cuda_attention_args t=a->attention;t.rows=n;t.context=end;
        t.q=rows(a->prep.q,at,n,12288);t.out=rows(a->attention.out,at,n,12288);
        st=lie_cuda_attention_storage_enqueue(&t,capacity,e);if(st!=LIE_OK)return st;
        at+=n;previous=n;
    }
    st=lie_cuda_attn_tile_control(a,a->prep.rows,previous,1,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_gate_enqueue(&a->gate,e);if(st!=LIE_OK)return st;
    st=lie_cuda_qmm_guarded_enqueue_summed(&a->output,a->gate.status,e);if(st!=LIE_OK)return st;
    return lie_cuda_attn_block_check(a,e);
}
