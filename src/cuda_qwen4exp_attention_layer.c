/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/model.py::DecoderLayer, QSA attention arm. */
#include "lie/cuda_qwen4exp_attention_layer.h"
#include "cuda_qwen4exp_hc_branch_internal.h"
#include "cuda_qwen4exp_ffn_internal.h"
#include "cuda_qwen4exp_layer_internal.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <stdint.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}

lie_status lie_cuda_qwen4exp_attention_layer_validate(
    const lie_cuda_qwen4exp_attention_layer_args *a,
    lie_cuda_qwen4exp_attention_layer_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
       a->struct_bytes!=sizeof(*a))
        return invalid(e,"Invalid Qwen4Exp attention layer ABI");
    lie_cuda_qwen4exp_attention_layer_sizes z;
    lie_status s=lie_cuda_qwen4exp_hc_readout_validate(&a->attention_readout,
        &z.attention_readout,e);if(s!=LIE_OK)return s;
    s=a->multi_storage?
        lie_cuda_qwen4exp_attention_multi_storage_validate(&a->attention,
            a->multi_storage,&z.attention,e):
        lie_cuda_qwen4exp_attention_validate(&a->attention,&z.attention,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_validate(&a->attention_writeback,
        &z.attention_writeback,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_ffn_validate(&a->ffn,&z.ffn,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_norm_validate(&a->attention_writeback,
        &a->ffn.readout,e);if(s!=LIE_OK)return s;

    const lie_cuda_qwen4exp_hc_readout_args *r=&a->attention_readout;
    const lie_cuda_qwen4exp_attention_args *t=&a->attention;
    const lie_cuda_qwen4exp_hc_branch_args *w=&a->attention_writeback;
    const lie_cuda_qwen4exp_ffn_args *f=&a->ffn;
    if(r->mode!=t->mode||r->mode!=f->readout.mode||r->rows!=t->rows||r->rows!=w->rows||r->rows!=f->readout.rows||
       r->stream!=t->stream||r->stream!=w->stream||r->stream!=f->readout.stream||
       r->mixed.data!=t->x.data||r->h.data!=w->h.data||r->pss.data!=w->pss.data||
       r->injection.data!=w->inject.data||t->branch_output.data!=w->branch.data||
       t->gate.status.data!=w->fault.data||
       overlaps(t->gate.status,4u,f->moe.status,4u)||
       f->readout.h.data!=w->hout.data||f->readout.pss.data!=w->pss.data)
        return invalid(e,"Qwen4Exp attention layer stages do not share ordered H/PSS/branch loans or keep sticky statuses separate");

    /* H, PSS and injection remain live until the attention branch write-back.
     * QSA workspaces may not clobber those values between readout and commit. */
    const lie_cuda_span live[]={r->h,r->pss,r->injection};
    const uint64_t live_bytes[]={z.attention_readout.h_bytes,
        z.attention_readout.pss_bytes,z.attention_readout.injection_bytes};
    const lie_cuda_span scratch[]={t->x,t->q_projection,t->k_projection,
        t->v_projection,t->index_q_projection,t->index_k_projection,
        t->prep.projected,t->prep.q,t->prep.k,t->prep.v,t->prep.k_scales,
        t->prep.v_scales,t->prep.iq,t->prep.index_keys,t->prep.status,
        t->index.pooled,t->index.scores,t->index.pool_status,t->index.row_status,
        t->selection.ids,t->selection.counts,t->selection.sparse,t->selection.status,
        t->attention.partial_o,t->attention.partial_m,t->attention.partial_l,
        t->attention.out,t->attention.plan_status,t->attention.chunk_status,
        t->attention.status,t->gate.out,t->gate.sums,t->gate.status,
        t->branch_output,t->tile_control};
    const uint64_t scratch_bytes[]={z.attention.input_bytes,
        z.attention.q_projection_bytes,z.attention.k_projection_bytes,
        z.attention.v_projection_bytes,z.attention.index_q_projection_bytes,
        z.attention.index_k_projection_bytes,z.attention.projected_bytes,
        z.attention.prep.q,z.attention.prep.k,z.attention.prep.v,
        z.attention.prep.k_scales,z.attention.prep.v_scales,z.attention.prep.iq,
        z.attention.prep.index_keys,z.attention.prep.status,z.attention.index.pooled,
        z.attention.index.scores,z.attention.index.pool_status,
        z.attention.index.row_status,z.attention.selection.ids,
        z.attention.selection.counts,z.attention.selection.sparse,
        z.attention.selection.status,z.attention.attention.partial_o,
        z.attention.attention.partial_m,z.attention.attention.partial_l,
        z.attention.gate.input,z.attention.attention.plan_status,
        z.attention.attention.chunk_status,z.attention.attention.status,
        z.attention.gate.out,z.attention.gate.sums,z.attention.gate.status,
        z.attention.branch_output_bytes,t->tile_rows?8u:0u};
    for(unsigned i=0;i<sizeof(live)/sizeof(live[0]);++i)
        for(unsigned j=0;j<sizeof(scratch)/sizeof(scratch[0]);++j)
            if(overlaps(live[i],live_bytes[i],scratch[j],scratch_bytes[j]))
                return invalid(e,"Qwen4Exp attention scratch overlaps live HC state or injection");

    const lie_cuda_span readout_weights[]={r->norm.encoded,r->down.encoded,
        r->up.encoded,r->inject_weight.encoded};
    const lie_cuda_span attention_weights[]={t->q.encoded,t->k.encoded,t->v.encoded,
        t->index_q.encoded,t->index_k.encoded,t->output.encoded};
    const lie_cuda_span upstream=t->upstream_status;
    for(unsigned i=0;i<sizeof(live)/sizeof(live[0]);++i) {
        if(upstream.data&&overlaps(live[i],live_bytes[i],upstream,4))
            return invalid(e,"Qwen4Exp upstream status overlaps live HC state or injection");
        for(unsigned j=0;j<sizeof(readout_weights)/sizeof(readout_weights[0]);++j)
            if(overlaps(live[i],live_bytes[i],readout_weights[j],readout_weights[j].bytes))
                return invalid(e,"Qwen4Exp HC state or injection overlaps an attention readout weight");
        for(unsigned j=0;j<sizeof(attention_weights)/sizeof(attention_weights[0]);++j)
            if(overlaps(live[i],live_bytes[i],attention_weights[j],attention_weights[j].bytes))
                return invalid(e,"Qwen4Exp HC state or injection overlaps an attention weight");
    }
    for(unsigned j=0;j<sizeof(readout_weights)/sizeof(readout_weights[0]);++j)
        if(upstream.data&&overlaps(upstream,4,readout_weights[j],readout_weights[j].bytes))
            return invalid(e,"Qwen4Exp upstream status overlaps an attention readout weight");
    const lie_cuda_span readout_scratch[]={r->normed,r->down_logits,
        r->inject_logits,r->activations,r->up_output,r->mixed};
    const uint64_t readout_scratch_bytes[]={z.attention_readout.normed_bytes,
        z.attention_readout.down_logits_bytes,z.attention_readout.inject_logits_bytes,
        z.attention_readout.activation_bytes,z.attention_readout.up_output_bytes,
        z.attention_readout.mixed_bytes};
    for(unsigned j=0;j<sizeof(readout_scratch)/sizeof(readout_scratch[0]);++j)
        if(upstream.data&&overlaps(upstream,4,readout_scratch[j],readout_scratch_bytes[j]))
            return invalid(e,"Qwen4Exp upstream status overlaps attention readout scratch");

    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_attention_layer_continue_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    lie_cuda_qwen4exp_attention_layer_sizes z;
    lie_status s=lie_cuda_qwen4exp_attention_layer_validate(a,&z,e);
    if(s!=LIE_OK)return s;
    (void)z;
    if(next) {
        s=lie_cuda_qwen4exp_hc_grouped_norm_validate(&a->ffn.grouped_writeback,next,e);
        if(s!=LIE_OK)return s;
    }
    s=normalized?lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(&a->attention_readout,e):
        lie_cuda_qwen4exp_hc_readout_enqueue(&a->attention_readout,e);
    if(s!=LIE_OK)return s;
    s=a->multi_storage?
        lie_cuda_qwen4exp_attention_multi_storage_enqueue(&a->attention,
            a->multi_storage,e):
        lie_cuda_qwen4exp_attention_enqueue(&a->attention,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a->attention_writeback,&a->ffn.readout,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_ffn_continue_enqueue(&a->ffn,1u,next,e);
}
lie_status lie_cuda_qwen4exp_attention_layer_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_attention_layer_continue_enqueue(a,0u,NULL,e);
}
