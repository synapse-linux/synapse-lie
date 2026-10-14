/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_output_projection.h"
static lie_cuda_span rows(lie_cuda_span p,uint32_t at,uint32_t n,uint64_t stride) {
    return (lie_cuda_span){(char*)p.data+(uint64_t)at*stride,(uint64_t)n*stride};
}
static lie_status tiled(const lie_cuda_attn_block_args *a,lie_error *e) {
    uint32_t previous=0;
    lie_cuda_span sticky={(char*)a->tile_control.data+4,4};
    lie_cuda_qsa_score_args pool=a->index;pool.rows=a->prep.rows;pool.position=a->prep.position;
    pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
    lie_status s=lie_cuda_qsa_pool_guarded_enqueue(&pool,a->prep.status,e);if(s!=LIE_OK)return s;
    for(uint32_t at=0;at<a->prep.rows;) {
        uint32_t n=a->prep.rows-at;if(n>a->tile_rows)n=a->tile_rows;
        s=lie_cuda_attn_tile_control(a,at,previous,0,e);if(s!=LIE_OK)return s;
        lie_cuda_qsa_score_args q=a->index;q.rows=n;q.queries=rows(a->prep.iq,at,n,4*128*2);
        /* The graph binds context to position+piece_rows. Each original
         * prompt launch ends at this window; capacities/strides stay fixed. */
        q.context=a->index.context-a->prep.rows+at+n;
        lie_cuda_qsa_select_args selection=a->selection;selection.rows=n;
        selection.context=q.context;
        lie_cuda_attention_args attention=a->attention;attention.rows=n;
        attention.context=q.context;
        attention.q=rows(a->prep.q,at,n,6144*2);
        attention.out=rows(a->attention.out,at,n,6144*2);
        s=lie_cuda_qsa_rows_guarded_enqueue(&q,sticky,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qsa_select_guarded_enqueue(&selection,q.pool_status,q.row_status,e);if(s!=LIE_OK)return s;
        s=lie_cuda_attention_enqueue(&attention,e);if(s!=LIE_OK)return s;
        at+=n;previous=n;
    }
    return lie_cuda_attn_tile_control(a,a->prep.rows,previous,1,e);
}
static lie_status enqueue(const lie_cuda_attn_block_args *a,int summed,lie_cuda_span guard,lie_error *e) {
    lie_status s=guard.data?lie_cuda_attn_block_guard_validate(a,guard,e):lie_cuda_attn_block_validate(a,e);if (s!=LIE_OK) return s;
    lie_cuda_qmm_sizes os;s=lie_cuda_output_plan(&a->output,&os,e);if(s!=LIE_OK)return s;
    if(guard.data)s=summed?lie_cuda_qmm_guarded_enqueue_summed(&a->input,guard,e):lie_cuda_qmm_guarded_enqueue(&a->input,guard,e);
    else s=summed?lie_cuda_qmm_enqueue_summed(&a->input,e):lie_cuda_qmm_enqueue(&a->input,e);
    if(s!=LIE_OK)return s;
    s=guard.data?lie_cuda_attn_prep_guard_enqueue(&a->prep,guard,e):lie_cuda_attn_prep_enqueue(&a->prep,e);if (s!=LIE_OK) return s;
    if(a->tile_rows) { s=tiled(a,e);if(s!=LIE_OK)return s; }
    else {
        s=lie_cuda_qsa_score_guarded_enqueue(&a->index,a->prep.status,e);if (s!=LIE_OK) return s;
        s=lie_cuda_qsa_select_guarded_enqueue(&a->selection,a->index.pool_status,a->index.row_status,e);if (s!=LIE_OK) return s;
        s=lie_cuda_attention_enqueue(&a->attention,e);if (s!=LIE_OK) return s;
    }
    s=lie_cuda_attn_gate_enqueue(&a->gate,e);if (s!=LIE_OK) return s;
    s=a->output.output_f32?lie_cuda_qmm_partials_guard_enqueue(&a->output,os.split_k,a->gate.status,e):
        lie_cuda_qmm_guarded_enqueue_summed(&a->output,a->gate.status,e);if (s!=LIE_OK) return s;
    return lie_cuda_attn_block_check(a,e);
}
lie_status lie_cuda_attn_block_enqueue(const lie_cuda_attn_block_args *a,lie_error *e) { return enqueue(a,0,(lie_cuda_span){0},e); }
lie_status lie_cuda_attn_block_enqueue_summed(const lie_cuda_attn_block_args *a,lie_error *e) { return enqueue(a,1,(lie_cuda_span){0},e); }
lie_status lie_cuda_attn_block_guard_enqueue(const lie_cuda_attn_block_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_attn_block_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,0,g,e):s;
}
lie_status lie_cuda_attn_block_guard_enqueue_summed(const lie_cuda_attn_block_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_attn_block_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,1,g,e):s;
}
