/* SPDX-License-Identifier: MIT */
#include "cuda_attn_layer_internal.h"
#include "lie/cuda_pre_moe.h"

static lie_status pre_moe(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,
    lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_layer_device(a,e);if(st!=LIE_OK)return st;
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);if(incoming)w[0]=*incoming;
    st=lie_cuda_hc_prompt_block_guard_enqueue(&w[0],&a->attention_hc,profiles?&profiles[0]:NULL,qualified,guard,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_block_multi_storage_enqueue_summed(&a->attention,b,guard,e);if(st!=LIE_OK)return st;
    return lie_cuda_hc_prompt_block_guard_enqueue(&w[1],&a->mlp_hc,profiles?&profiles[1]:NULL,qualified,a->attention.status,e);
}
lie_status lie_cuda_attn_layer_multi_storage_pre_moe_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,
    lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_layer_deferred_multi_storage_validate(a,b,incoming,profiles,qualified,guard,e);
    return st==LIE_OK?pre_moe(a,b,incoming,profiles,qualified,guard,e):st;
}

lie_status lie_cuda_attn_layer_deferred_multi_storage_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,
    lie_cuda_span guard,lie_cuda_hc_writeback_args *pending,lie_error *e) {
    lie_status st=lie_cuda_attn_layer_deferred_multi_storage_validate(a,b,incoming,profiles,qualified,guard,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_layer_storage_pending_validate(a,b,incoming,profiles,guard,pending,e);if(st!=LIE_OK)return st;
    st=pre_moe(a,b,incoming,profiles,qualified,guard,e);if(st!=LIE_OK)return st;
    st=lie_cuda_moe_pairs_guard_enqueue(&a->moe,a->attention.status,e);if(st!=LIE_OK)return st;
    st=lie_cuda_attn_layer_guard_check(a,guard,e);
    if(st==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);*pending=w[2]; }
    return st;
}
