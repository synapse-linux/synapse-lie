/* SPDX-License-Identifier: MIT */
#include "cuda_linear_cycle_internal.h"
#include "lie/cuda_pre_moe.h"
#include "cuda_output_projection.h"
static int same(lie_cuda_span a,lie_cuda_span b){return a.data==b.data && a.bytes==b.bytes;}
static lie_status binding(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket ticket,uint32_t li,lie_error *e) {
    const lie_cuda_gdn_round_args *r=&a->round;
    lie_cuda_gdn_cycle_weights w={r->front.buffers[LIE_GDN_IO_CONV_W],r->front.buffers[LIE_GDN_IO_A_LOG],
        r->front.buffers[LIE_GDN_IO_DT_BIAS],r->back.buffers[LIE_GDN_IO_NORM_W],r->back.epsilon,r->front.convention};
    lie_cuda_gdn_round_args c;lie_status s=lie_cuda_gdn_cycle_layer(cycle,ticket,li,&w,&c,e);if(s!=LIE_OK)return s;
    if(r->front.rows!=c.front.rows || r->front.streams!=c.front.streams || r->front.nk!=c.front.nk || r->front.nv!=c.front.nv ||
       r->front.stream!=c.front.stream || r->front.launch.device!=c.front.launch.device || r->tree.nodes!=c.tree.nodes ||
       r->tree.max_rows!=c.tree.max_rows || r->tree.slots!=c.tree.slots || r->tree.pending_nodes!=c.tree.pending_nodes ||
       r->tree.pending_width!=c.tree.pending_width || r->tree.pending_row_stride!=c.tree.pending_row_stride ||
       r->tree.pending_count_stride!=c.tree.pending_count_stride ||
       !same(r->front.conv_loans,c.front.conv_loans) || !same(r->tree.state_loans,c.tree.state_loans))return LIE_INVALID;
    for(unsigned i=0;i<LIE_GDN_IO_BUFFER_COUNT;++i)
        if(!same(r->front.buffers[i],c.front.buffers[i]) || !same(r->back.buffers[i],c.back.buffers[i]))return LIE_INVALID;
    for(unsigned i=0;i<LIE_GDN_TREE_BUFFER_COUNT;++i)if(!same(r->tree.buffers[i],c.tree.buffers[i]))return LIE_INVALID;
    return LIE_OK;
}
static lie_status pre_moe(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket ticket,uint32_t li,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,
    lie_error *e) {
    lie_status r;lie_cuda_qmm_sizes os;r=lie_cuda_output_plan(&a->output_projection,&os,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_cycle_writebacks(a,w);if(incoming)w[0]=*incoming;
#define ENQUEUE(x) do {r=(x);if(r!=LIE_OK)return r;} while(0)
    ENQUEUE(lie_cuda_hc_prompt_block_guard_enqueue(&w[0],&a->attention_hc,profiles?&profiles[0]:NULL,qualified,guard,e));
    ENQUEUE(lie_cuda_qmm_guarded_enqueue_summed(&a->projection,guard,e));
    ENQUEUE(lie_cuda_gdn_cycle_enqueue(cycle,ticket,li,&a->round,guard,e));
    ENQUEUE(a->output_projection.output_f32?
        lie_cuda_qmm_partials_guard_enqueue(&a->output_projection,os.split_k,guard,e):
        lie_cuda_qmm_guarded_enqueue_summed(&a->output_projection,guard,e));
    ENQUEUE(lie_cuda_hc_prompt_block_guard_enqueue(&w[1],&a->mlp_hc,profiles?&profiles[1]:NULL,qualified,guard,e));
    return LIE_OK;
#undef ENQUEUE
}
lie_status lie_cuda_linear_cycle_pre_moe_enqueue(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket ticket,uint32_t li,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    if(!cycle || ticket.owner==NULL)return LIE_INVALID;
    lie_status r=lie_cuda_linear_cycle_validate(a,incoming,profiles,qualified,guard,e);if(r!=LIE_OK)return r;
    r=binding(a,cycle,ticket,li,e);if(r!=LIE_OK)return r;
    return pre_moe(a,cycle,ticket,li,incoming,profiles,qualified,guard,e);
}
lie_status lie_cuda_linear_cycle_enqueue(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket ticket,uint32_t li,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,
    lie_cuda_hc_writeback_args *pending,lie_error *e) {
    if(!pending)return LIE_INVALID;
    lie_status r=lie_cuda_linear_cycle_pre_moe_enqueue(a,cycle,ticket,li,incoming,profiles,qualified,guard,e);if(r!=LIE_OK)return r;
    r=lie_cuda_moe_pairs_guard_enqueue(&a->moe,guard,e);if(r!=LIE_OK)return r;
    r=lie_cuda_linear_cycle_check(a,guard,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_cycle_writebacks(a,w);*pending=w[2];return LIE_OK;
}
