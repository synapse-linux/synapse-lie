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
lie_status lie_cuda_qwen4exp_recurrent_layer_validate(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,
    lie_cuda_qwen4exp_recurrent_layer_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
       a->struct_bytes!=sizeof(*a))
        return invalid(e,"Invalid Qwen4Exp recurrent layer ABI");
    lie_cuda_qwen4exp_recurrent_layer_sizes z;
    lie_status s=lie_cuda_qwen4exp_hc_readout_validate(&a->attention_readout,
        &z.attention_readout,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_gdn_validate(&a->recurrent,&z.recurrent,e);if(s!=LIE_OK)return s;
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
    lie_cuda_gdn_args core;
    s=bind_gdn(g,&core,e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_sizes core_sizes;
    s=lie_cuda_gdn_validate(&core,&core_sizes,e);if(s!=LIE_OK)return s;

    /* The attention readout's mixed row and injection remain live through
     * their immediate consumers. They must not share storage with GDN state
     * writes; the explicit mixed/injection aliases above are read-only. */
    const lie_cuda_span readout_outputs[]={r->normed,r->down_logits,
        r->inject_logits,r->activations,r->up_output,r->injection};
    const uint64_t readout_output_bytes[]={z.attention_readout.normed_bytes,
        z.attention_readout.down_logits_bytes,z.attention_readout.inject_logits_bytes,
        z.attention_readout.activation_bytes,z.attention_readout.up_output_bytes,
        z.attention_readout.injection_bytes};
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<LIE_GDN_BUFFER_COUNT;++j) {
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
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<LIE_GDN_BUFFER_COUNT;++j) {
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
    s=lie_cuda_qwen4exp_gdn_enqueue(&a->recurrent,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a->attention_writeback,&a->ffn.readout,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_ffn_continue_enqueue(&a->ffn,1u,next,e);
}
lie_status lie_cuda_qwen4exp_recurrent_layer_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(a,0u,NULL,e);
}
