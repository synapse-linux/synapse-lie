/* SPDX-License-Identifier: MIT */
#include "cuda_linear_internal.h"
#include "lie/cuda_pre_moe.h"
#include "cuda_gdn_internal.h"
static lie_status enqueue(const lie_cuda_linear_layer_args *a,lie_cuda_span guard,const lie_cuda_hc_prompt_profile *profiles,uint32_t write_norm,lie_error *e) {
    lie_status s=profiles?lie_cuda_linear_layer_prompt_guard_validate(a,profiles,guard,e):(guard.data?lie_cuda_linear_layer_guard_validate(a,guard,e):lie_cuda_linear_layer_validate(a,e));if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(&a->gdn.gdn,e);if (s!=LIE_OK) return s;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);
    if(write_norm) {
        if(write_norm!=1)return LIE_INVALID;
        s=lie_cuda_hc_prompt_block_validate(&w[0],&a->attention_hc,profiles?&profiles[0]:NULL,1,guard,e);if(s!=LIE_OK)return s;
        s=lie_cuda_hc_prompt_block_validate(&w[1],&a->mlp_hc,profiles?&profiles[1]:NULL,1,guard,e);if(s!=LIE_OK)return s;
    }
    if(write_norm)s=lie_cuda_hc_prompt_block_guard_enqueue(&w[0],&a->attention_hc,profiles?&profiles[0]:NULL,1,guard,e);
    else {
    s=guard.data?lie_cuda_hc_writeback_guard_enqueue(&w[0],guard,e):lie_cuda_hc_writeback_enqueue(&w[0],e);if (s!=LIE_OK) return s;
    s=profiles?lie_cuda_hc_prompt_guard_enqueue(&a->attention_hc,&profiles[0],guard,e):(guard.data?lie_cuda_hc_guard_enqueue(&a->attention_hc,guard,e):lie_cuda_hc_enqueue(&a->attention_hc,e));if (s!=LIE_OK) return s;
    }
    if(s!=LIE_OK)return s;
    s=guard.data?lie_cuda_gdn_block_guard_enqueue_summed(&a->gdn,guard,e):lie_cuda_gdn_block_enqueue_summed(&a->gdn,e);if (s!=LIE_OK) return s;
    if(write_norm)s=lie_cuda_hc_prompt_block_guard_enqueue(&w[1],&a->mlp_hc,profiles?&profiles[1]:NULL,1,guard,e);
    else {
    s=guard.data?lie_cuda_hc_writeback_guard_enqueue(&w[1],guard,e):lie_cuda_hc_writeback_enqueue(&w[1],e);if (s!=LIE_OK) return s;
    s=profiles?lie_cuda_hc_prompt_guard_enqueue(&a->mlp_hc,&profiles[1],guard,e):(guard.data?lie_cuda_hc_guard_enqueue(&a->mlp_hc,guard,e):lie_cuda_hc_enqueue(&a->mlp_hc,e));if (s!=LIE_OK) return s;
    }
    if(s!=LIE_OK)return s;
    s=guard.data?lie_cuda_moe_pairs_guard_enqueue(&a->moe,guard,e):lie_cuda_moe_pairs_enqueue(&a->moe,e);if (s!=LIE_OK) return s;
    lie_cuda_span fault={(char*)a->moe.plan.counts.data+8,4};
    s=lie_cuda_hc_writeback_guard_enqueue(&w[2],fault,e);if (s!=LIE_OK) return s;
    return guard.data?lie_cuda_linear_guard_check(a,guard,e):lie_cuda_linear_check(a,e);
}
lie_status lie_cuda_linear_layer_enqueue(const lie_cuda_linear_layer_args *a,lie_error *e) { return enqueue(a,(lie_cuda_span){0},NULL,0,e); }
lie_status lie_cuda_linear_layer_guard_enqueue(const lie_cuda_linear_layer_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_linear_layer_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,g,NULL,0,e):s;
}
lie_status lie_cuda_linear_layer_prompt_guard_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_prompt_profile profiles[2],lie_cuda_span guard,lie_error *e) {
    lie_status s=lie_cuda_linear_layer_prompt_guard_validate(a,profiles,guard,e);return s==LIE_OK?enqueue(a,guard,profiles,0,e):s;
}

lie_status lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    if(qualified>1)return LIE_INVALID;
    lie_status s=lie_cuda_linear_layer_prompt_guard_validate(a,profiles,guard,e);
    return s==LIE_OK?enqueue(a,guard,profiles,qualified,e):s;
}

lie_status lie_cuda_linear_layer_pre_moe_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,
    lie_error *e) {
    lie_status s=lie_cuda_linear_layer_deferred_validate(a,incoming,profiles,qualified,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_device(&a->gdn.gdn,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);if(incoming)w[0]=*incoming;
    s=lie_cuda_hc_prompt_block_guard_enqueue(&w[0],&a->attention_hc,profiles?&profiles[0]:NULL,qualified,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_block_guard_enqueue_summed(&a->gdn,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_prompt_block_guard_enqueue(&w[1],&a->mlp_hc,profiles?&profiles[1]:NULL,qualified,guard,e);if(s!=LIE_OK)return s;
    return LIE_OK;
}
lie_status lie_cuda_linear_layer_deferred_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,
    lie_cuda_hc_writeback_args *pending,lie_error *e) {
    if(!pending)return LIE_INVALID;
    lie_status s=lie_cuda_linear_layer_pre_moe_enqueue(a,incoming,profiles,qualified,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_moe_pairs_guard_enqueue(&a->moe,guard,e);if(s!=LIE_OK)return s;
    /* Fold branch/plan failures into a persistent status before scratch reuse.
     * Residual/PSS here precede the pending MoE; its arithmetic is deferred. */
    s=lie_cuda_linear_guard_check(a,guard,e);
    if(s==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);*pending=w[2]; }return s;
}
