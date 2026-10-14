/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/model.py::DecoderLayer, recurrent attention arm. */
#include "lie/cuda_qwen4exp_recurrent_layer.h"
#include "cuda_qwen4exp_hc_branch_internal.h"
#include "cuda_qwen4exp_ffn_internal.h"
#include "cuda_qwen4exp_layer_internal.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status bind_gdn(const lie_cuda_qwen4exp_gdn_args *a,
                           lie_cuda_gdn_args *g,lie_error *e) {
    if(!a||!g)return invalid(e,"Missing Qwen4Exp recurrent GDN descriptor");
    *g=a->gdn;g->abi_version=LIE_CUDA_GDN_ABI;g->struct_bytes=sizeof(*g);
    g->rows=a->rows;g->nk=16;g->nv=48;g->stream=a->stream;
    g->buffers[LIE_GDN_PROJECTION]=a->packed_projection;
    g->buffers[LIE_GDN_CONV_WEIGHT]=a->convolution.encoded;
    g->buffers[LIE_GDN_A_LOG]=a->a_log.encoded;
    g->buffers[LIE_GDN_DT_BIAS]=a->dt_bias.encoded;
    g->buffers[LIE_GDN_NORM]=a->norm.encoded;
    g->buffers[LIE_GDN_OUTPUT]=a->value_output;
    return LIE_OK;
}
static void outer_add(lie_cuda_span *spans,uint32_t *count,
    lie_cuda_span span,uint64_t bytes) {
    if(!bytes)return;
    span.bytes=bytes;
    for(uint32_t i=0;i<*count;++i)
        if(spans[i].data==span.data&&spans[i].bytes==span.bytes)return;
    spans[(*count)++]=span;
}
static int same_span(lie_cuda_span a,lie_cuda_span b) {
    return a.data==b.data&&a.bytes==b.bytes;
}
static lie_status multi_cycle_args(const lie_cuda_qwen4exp_recurrent_layer_args *a,
    const lie_cuda_qwen4exp_recurrent_layer_sizes *z,
    lie_cuda_qwen4exp_gdn_cycle_args *out,lie_cuda_span *outer,
    uint32_t *outer_count,lie_error *e) {
    const lie_cuda_qwen4exp_gdn_multi_binding *b=a->multi_cycle;
    const lie_cuda_qwen4exp_gdn_args *g=&a->recurrent;
    if(!b||(uintptr_t)b%_Alignof(lie_cuda_qwen4exp_gdn_multi_binding)||
       b->abi_version!=LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI||
       b->struct_bytes!=sizeof(*b)||b->reserved||!b->owner||
       !b->ticket.generation||((b->guard.data==NULL)!=(b->guard.bytes==0u))||
       (b->guard.data&&b->guard.bytes!=sizeof(uint32_t)))
        return invalid(e,"Invalid Qwen4Exp recurrent multi-cycle binding");
    if(!same_span(b->weights.conv_w,g->convolution.encoded)||
       !same_span(b->weights.a_log,g->a_log.encoded)||
       !same_span(b->weights.dt_bias,g->dt_bias.encoded)||
       !same_span(b->weights.norm_w,g->norm.encoded)||
       b->weights.epsilon!=g->gdn.epsilon ||
       b->weights.convention!=g->gdn.convention)
        return invalid(e,"Qwen4Exp recurrent multi-cycle weights differ from the layer tensors");
    lie_cuda_qwen4exp_gdn_cycle_args cycle={
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_CYCLE_ABI,
        .struct_bytes=sizeof(cycle),.weights=b->weights,.output=g->output,
        .branch_output=g->branch_output,.guard=b->guard};
    cycle.projection=(lie_cuda_qwen4exp_gdn_projection_args){
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_PROJECTION_ABI,
        .struct_bytes=sizeof(cycle.projection),.rows=g->rows,
        .input_stride=g->input_stride,.mode=g->gdn.mode,
        .projection_fused=g->projection_fused,.stream=g->stream,
        .qkv=g->qkv,.gate=g->gate,.beta=g->beta,.alpha=g->alpha,
        .x=g->x,.projected=g->projected,.q8_partials=g->q8_partials};

    uint32_t n=0;
    const lie_cuda_qwen4exp_hc_readout_args *r=&a->attention_readout;
    outer_add(outer,&n,r->h,z->attention_readout.h_bytes);
    outer_add(outer,&n,r->pss,z->attention_readout.pss_bytes);
    outer_add(outer,&n,r->normed,z->attention_readout.normed_bytes);
    outer_add(outer,&n,r->down_logits,z->attention_readout.down_logits_bytes);
    outer_add(outer,&n,r->inject_logits,z->attention_readout.inject_logits_bytes);
    outer_add(outer,&n,r->activations,z->attention_readout.activation_bytes);
    outer_add(outer,&n,r->up_output,z->attention_readout.up_output_bytes);
    outer_add(outer,&n,r->injection,z->attention_readout.injection_bytes);
    if(!same_span(r->q8_partials,g->q8_partials))
        outer_add(outer,&n,r->q8_partials,r->q8_partials.bytes);
    outer_add(outer,&n,r->norm.encoded,r->norm.encoded.bytes);
    outer_add(outer,&n,r->down.encoded,r->down.encoded.bytes);
    outer_add(outer,&n,r->up.encoded,r->up.encoded.bytes);
    outer_add(outer,&n,r->inject_weight.encoded,r->inject_weight.encoded.bytes);
    outer_add(outer,&n,g->packed_projection,z->recurrent.packed_projection_bytes);
    outer_add(outer,&n,g->value_output,z->recurrent.value_output_bytes);
    outer_add(outer,&n,g->status,sizeof(uint32_t));
    outer_add(outer,&n,g->convolution.encoded,g->convolution.encoded.bytes);
    outer_add(outer,&n,g->a_log.encoded,g->a_log.encoded.bytes);
    outer_add(outer,&n,g->dt_bias.encoded,g->dt_bias.encoded.bytes);
    outer_add(outer,&n,g->norm.encoded,g->norm.encoded.bytes);
    outer_add(outer,&n,a->attention_writeback.hout,z->attention_writeback.hout);

    const lie_cuda_qwen4exp_hc_readout_args *f=&a->ffn.readout;
    outer_add(outer,&n,f->normed,z->ffn.readout.normed_bytes);
    outer_add(outer,&n,f->down_logits,z->ffn.readout.down_logits_bytes);
    outer_add(outer,&n,f->inject_logits,z->ffn.readout.inject_logits_bytes);
    outer_add(outer,&n,f->activations,z->ffn.readout.activation_bytes);
    outer_add(outer,&n,f->up_output,z->ffn.readout.up_output_bytes);
    outer_add(outer,&n,f->mixed,z->ffn.readout.mixed_bytes);
    outer_add(outer,&n,f->injection,z->ffn.readout.injection_bytes);
    if(!same_span(f->q8_partials,g->q8_partials))
        outer_add(outer,&n,f->q8_partials,f->q8_partials.bytes);
    outer_add(outer,&n,f->norm.encoded,f->norm.encoded.bytes);
    outer_add(outer,&n,f->down.encoded,f->down.encoded.bytes);
    outer_add(outer,&n,f->up.encoded,f->up.encoded.bytes);
    outer_add(outer,&n,f->inject_weight.encoded,f->inject_weight.encoded.bytes);
    const lie_cuda_qwen4exp_moe_args *m=&a->ffn.moe;
    outer_add(outer,&n,m->router.encoded,m->router.encoded.bytes);
    outer_add(outer,&n,m->shared_router.encoded,m->shared_router.encoded.bytes);
    outer_add(outer,&n,m->gate_experts.encoded,m->gate_experts.encoded.bytes);
    outer_add(outer,&n,m->up_experts.encoded,m->up_experts.encoded.bytes);
    outer_add(outer,&n,m->down_experts.encoded,m->down_experts.encoded.bytes);
    outer_add(outer,&n,m->shared_gate.encoded,m->shared_gate.encoded.bytes);
    outer_add(outer,&n,m->shared_up.encoded,m->shared_up.encoded.bytes);
    outer_add(outer,&n,m->shared_down.encoded,m->shared_down.encoded.bytes);
    outer_add(outer,&n,m->router_logits,z->ffn.moe.router_logits_bytes);
    outer_add(outer,&n,m->shared_logit,z->ffn.moe.shared_logit_bytes);
    outer_add(outer,&n,m->logits,z->ffn.moe.logits_bytes);
    outer_add(outer,&n,m->expert_ids,z->ffn.moe.expert_id_bytes);
    outer_add(outer,&n,m->route_weights,z->ffn.moe.route_weight_bytes);
    outer_add(outer,&n,m->routed_activations,z->ffn.moe.routed_activation_bytes);
    outer_add(outer,&n,m->shared_gate_logits,z->ffn.moe.shared_gate_logits_bytes);
    outer_add(outer,&n,m->shared_up_logits,z->ffn.moe.shared_up_logits_bytes);
    outer_add(outer,&n,m->shared_activations,z->ffn.moe.shared_activation_bytes);
    outer_add(outer,&n,m->shared_down_output,z->ffn.moe.shared_down_bytes);
    outer_add(outer,&n,m->expert_outputs,z->ffn.moe.expert_output_bytes);
    outer_add(outer,&n,m->status,z->ffn.moe.status_bytes);
    outer_add(outer,&n,m->route_members,z->ffn.moe.route_plan.members_bytes);
    outer_add(outer,&n,m->route_items,z->ffn.moe.route_plan.items_bytes);
    outer_add(outer,&n,m->route_counts,z->ffn.moe.route_plan.counts_bytes);
    outer_add(outer,&n,m->route_rank,z->ffn.moe.route_plan.rank_bytes);
    outer_add(outer,&n,m->route_hist,z->ffn.moe.route_plan.hist_bytes);
    /* Readout, recurrent projections and MoE share the admitted Q8 scratch
     * sequentially. The cycle already lists the exact loan as a base operand.
     * Different extents remain explicit so partial overlaps are still rejected. */
    if(!same_span(m->q8_partials,g->q8_partials))
        outer_add(outer,&n,m->q8_partials,m->q8_partials.bytes);
    cycle.extra_outer=outer;cycle.extra_outer_count=n;
    *out=cycle;*outer_count=n;
    (void)b;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_recurrent_layer_validate(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,
    lie_cuda_qwen4exp_recurrent_layer_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
       a->struct_bytes!=sizeof(*a))
        return invalid(e,"Invalid Qwen4Exp recurrent layer ABI");
    lie_cuda_qwen4exp_recurrent_layer_sizes z;
    lie_status s=lie_cuda_qwen4exp_hc_readout_validate(&a->attention_readout,
        &z.attention_readout,e);if(s!=LIE_OK)return s;
    if(a->multi_cycle) {
        lie_cuda_qwen4exp_gdn_args sizing=a->recurrent;
        const uint32_t clear[]={LIE_GDN_PROJECTION,LIE_GDN_CONV_WEIGHT,
            LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM,LIE_GDN_OUTPUT};
        for(unsigned i=0;i<sizeof(clear)/sizeof(clear[0]);++i)
            sizing.gdn.buffers[clear[i]]=(lie_cuda_span){0};
        s=lie_cuda_qwen4exp_gdn_plan(&sizing,&z.recurrent,e);
    } else s=lie_cuda_qwen4exp_gdn_validate(&a->recurrent,&z.recurrent,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_validate(&a->attention_writeback,
        &z.attention_writeback,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_ffn_validate(&a->ffn,&z.ffn,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_norm_validate(&a->attention_writeback,
        &a->ffn.readout,e);if(s!=LIE_OK)return s;

    const lie_cuda_qwen4exp_hc_readout_args *r=&a->attention_readout;
    const lie_cuda_qwen4exp_gdn_args *g=&a->recurrent;
    const lie_cuda_qwen4exp_hc_branch_args *w=&a->attention_writeback;
    const lie_cuda_qwen4exp_ffn_args *f=&a->ffn;
    if(r->mode!=g->gdn.mode||r->mode!=f->readout.mode||r->rows!=g->rows||r->rows!=w->rows||r->rows!=f->readout.rows||
       r->stream!=g->stream||r->stream!=w->stream||r->stream!=f->readout.stream||
       r->h.data!=w->h.data||r->pss.data!=w->pss.data||
       r->mixed.data!=g->x.data||r->injection.data!=w->inject.data||
       g->branch_output.data!=w->branch.data||
       f->readout.h.data!=w->hout.data||f->readout.pss.data!=w->pss.data)
        return invalid(e,"Qwen4Exp recurrent layer stages do not share the ordered H/PSS/branch loans");
    lie_cuda_gdn_args core={0};
    lie_cuda_gdn_sizes core_sizes={0};
    if(a->multi_cycle) {
        lie_cuda_qwen4exp_gdn_cycle_args cycle;
        lie_cuda_span outer[64];uint32_t outer_count=0;
        s=multi_cycle_args(a,&z,&cycle,outer,&outer_count,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_gdn_cycle_validate(a->multi_cycle->owner,
            a->multi_cycle->ticket,a->multi_cycle->cycle_layer,&cycle,e);
    } else {
        s=bind_gdn(g,&core,e);if(s!=LIE_OK)return s;
        s=lie_cuda_gdn_validate(&core,&core_sizes,e);
    }
    if(s!=LIE_OK)return s;

    /* The attention readout's mixed row and injection remain live through
     * their immediate consumers. They must not share storage with GDN state
     * writes; the explicit mixed/injection aliases above are read-only. */
    const lie_cuda_span readout_outputs[]={r->normed,r->down_logits,
        r->inject_logits,r->activations,r->up_output,r->injection};
    const uint64_t readout_output_bytes[]={z.attention_readout.normed_bytes,
        z.attention_readout.down_logits_bytes,z.attention_readout.inject_logits_bytes,
        z.attention_readout.activation_bytes,z.attention_readout.up_output_bytes,
        z.attention_readout.injection_bytes};
    for(unsigned i=0;!a->multi_cycle&&i<6;++i)for(unsigned j=0;j<LIE_GDN_BUFFER_COUNT;++j) {
        if(j==LIE_GDN_PROJECTION||j==LIE_GDN_OUTPUT)continue;
        uintptr_t x=(uintptr_t)readout_outputs[i].data,y=(uintptr_t)core.buffers[j].data;
        if(readout_output_bytes[i]&&core_sizes.bytes[j]&&
           (x<y?y-x<readout_output_bytes[i]:x-y<core_sizes.bytes[j]))
            return invalid(e,"Qwen4Exp attention readout scratch overlaps recurrent state or scratch");
    }
    const lie_cuda_span live_state[]={r->h,r->pss,w->hout,w->inject};
    const uint64_t live_state_bytes[]={z.attention_readout.h_bytes,
        z.attention_readout.pss_bytes,z.attention_writeback.hout,
        z.attention_writeback.inject};
    for(unsigned i=0;!a->multi_cycle&&i<4;++i)for(unsigned j=0;j<LIE_GDN_BUFFER_COUNT;++j) {
        if(j==LIE_GDN_PROJECTION||j==LIE_GDN_OUTPUT)continue;
        uintptr_t x=(uintptr_t)live_state[i].data,y=(uintptr_t)core.buffers[j].data;
        if(live_state_bytes[i]&&core_sizes.bytes[j]&&
           (x<y?y-x<live_state_bytes[i]:x-y<core_sizes.bytes[j]))
            return invalid(e,"Qwen4Exp residual state or injection overlaps recurrent state or scratch");
    }
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    lie_cuda_qwen4exp_recurrent_layer_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_recurrent_layer_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    (void)sizes;
    if(next) {
        s=lie_cuda_qwen4exp_hc_grouped_norm_validate(&a->ffn.grouped_writeback,next,e);
        if(s!=LIE_OK)return s;
    }
    s=normalized?lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(&a->attention_readout,e):
        lie_cuda_qwen4exp_hc_readout_enqueue(&a->attention_readout,e);
    if(s!=LIE_OK)return s;
    if(a->multi_cycle) {
        lie_cuda_qwen4exp_gdn_cycle_args cycle;
        lie_cuda_span outer[64];uint32_t outer_count=0;
        s=multi_cycle_args(a,&sizes,&cycle,outer,&outer_count,e);
        if(s==LIE_OK)s=lie_cuda_qwen4exp_gdn_cycle_enqueue(
            a->multi_cycle->owner,a->multi_cycle->ticket,
            a->multi_cycle->cycle_layer,&cycle,e);
    } else s=lie_cuda_qwen4exp_gdn_enqueue(&a->recurrent,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a->attention_writeback,&a->ffn.readout,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_ffn_continue_enqueue(&a->ffn,1u,next,e);
}
lie_status lie_cuda_qwen4exp_recurrent_layer_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(a,0u,NULL,e);
}
