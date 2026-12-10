/* SPDX-License-Identifier: MIT */
/* Bind active shared Qwen state/cache loans into the TensorFold layer graph. */
#include "lie/cuda_qwen4exp_state.h"
#include "lie/cuda_qwen4exp_ple_rows.h"
#include "cuda_attn_multi_internal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef union {
    lie_cuda_qwen4exp_recurrent_layer_args recurrent;
    lie_cuda_qwen4exp_attention_layer_args attention;
} staged_layer;

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span_has(lie_cuda_span s,uint64_t bytes) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&bytes<=s.bytes&&bytes<=UINTPTR_MAX-p;
}
static int valid_host(const void *,uint64_t,size_t);
static int streams_match(void *expected,const void *const *streams,uint32_t count) {
    if(!expected)return 0;
    for(uint32_t i=0;i<count;++i)if(streams[i]!=expected)return 0;
    return 1;
}
static int same_state_config(const lie_qwen_mlx_config *a,
    const lie_qwen_mlx_config *b) {
    if(a->hidden!=b->hidden||a->layers!=b->layers||a->vocab!=b->vocab||
       a->context!=b->context||a->heads!=b->heads||a->kv_heads!=b->kv_heads||
       a->head_dim!=b->head_dim||a->rotary_dim!=b->rotary_dim||
       a->rms_epsilon!=b->rms_epsilon||a->rope_theta!=b->rope_theta||
       a->key_heads!=b->key_heads||a->value_heads!=b->value_heads||
       a->key_dim!=b->key_dim||a->value_dim!=b->value_dim||
       a->conv_kernel!=b->conv_kernel||a->hc_streams!=b->hc_streams||
       a->experts!=b->experts||a->top_k!=b->top_k||
       a->moe_width!=b->moe_width||a->shared_width!=b->shared_width||
       a->hc_lowrank!=b->hc_lowrank||
       a->index_heads!=b->index_heads||a->index_kv_heads!=b->index_kv_heads||
       a->index_dim!=b->index_dim||a->index_budget!=b->index_budget||
       a->index_ratio!=b->index_ratio||a->ple_count!=b->ple_count||
       a->ple_dim!=b->ple_dim||a->ple_kernel!=b->ple_kernel||
       a->ngram_size!=b->ngram_size||a->ngram_heads!=b->ngram_heads||
       a->ple_eos!=b->ple_eos)return 0;
    for(uint32_t i=0;i<a->layers;++i)if(a->layer_types[i]!=b->layer_types[i])return 0;
    for(uint32_t i=0;i<a->ple_count;++i)if(a->ple_layers[i]!=b->ple_layers[i])return 0;
    return 1;
}
static int mul_u64(uint64_t a,uint64_t b,uint64_t *out) {
    if(a&&b>UINT64_MAX/a)return 0;
    *out=a*b;return 1;
}
static int cache_geometry(const lie_cuda_qwen_layer_state *s,uint32_t bits,
    uint32_t capacity) {
    const uint64_t row=bits?UINT64_C(512)*bits/8u:UINT64_C(1024);
    uint64_t kv,index,pooled,scales;
    if(!mul_u64(capacity,row,&kv)||!mul_u64(capacity,256u,&index)||
       !mul_u64(((uint64_t)capacity+3u)/4u,256u,&pooled)||
       !mul_u64(capacity,32u,&scales))return 0;
    return s->k.data&&s->v.data&&s->k.bytes==kv&&s->v.bytes==kv&&
        s->index_keys.data&&s->index_keys.bytes==index&&s->pooled.data&&
        s->pooled.bytes==pooled&&(!bits||
        (s->k_scales.data&&s->k_scales.bytes==scales&&s->v_scales.data&&
         s->v_scales.bytes==scales));
}
static int empty_span(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int empty_tensor(const lie_cuda_qwen4exp_tensor_view *v) {
    if(!v)return 1;
    if(v->encoded.data||v->encoded.bytes||v->type||v->rank)return 0;
    for(uint32_t i=0;i<LIE_GGUF_RANK_LIMIT;++i)if(v->dimensions[i])return 0;
    return 1;
}
static const lie_cuda_qwen4exp_hc_readout_args *readout_for_layer(
    const lie_cuda_qwen4exp_decoder_layer *layer,uint32_t kind) {
    if(!layer||layer->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       layer->struct_bytes!=sizeof(*layer)||layer->kind!=kind)return NULL;
    if(kind==LIE_QWEN4EXP_RECURRENT) {
        const lie_cuda_qwen4exp_recurrent_layer_args *op=layer->operation.recurrent;
        if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
           op->struct_bytes!=sizeof(*op))return NULL;
        return &op->attention_readout;
    }
    if(kind==LIE_QWEN4EXP_QSA_ATTENTION) {
        const lie_cuda_qwen4exp_attention_layer_args *op=layer->operation.attention;
        if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
           op->struct_bytes!=sizeof(*op))return NULL;
        return &op->attention_readout;
    }
    return NULL;
}
static lie_cuda_qwen4exp_hc_readout_args *ffn_readout_for_layer(
    lie_cuda_qwen4exp_decoder_layer *layer,uint32_t kind) {
    if(!layer||layer->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       layer->struct_bytes!=sizeof(*layer)||layer->kind!=kind)return NULL;
    if(kind==LIE_QWEN4EXP_RECURRENT) {
        lie_cuda_qwen4exp_recurrent_layer_args *op=layer->operation.recurrent;
        if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
           op->struct_bytes!=sizeof(*op))return NULL;
        return &op->ffn.readout;
    }
    if(kind==LIE_QWEN4EXP_QSA_ATTENTION) {
        lie_cuda_qwen4exp_attention_layer_args *op=layer->operation.attention;
        if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
           op->struct_bytes!=sizeof(*op))return NULL;
        return &op->ffn.readout;
    }
    return NULL;
}
static int slice(lie_cuda_span source,uint64_t offset,uint64_t bytes,
    lie_cuda_span *out) {
    uintptr_t base=(uintptr_t)source.data;
    if(!out||!base||offset>source.bytes||bytes>source.bytes-offset||
       offset>UINTPTR_MAX-base)return 0;
    *out=(lie_cuda_span){(void *)(base+(uintptr_t)offset),bytes};return 1;
}

static int span_overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&x&&y&&
        (x<y?y-x<a.bytes:x-y<b.bytes);
}

static lie_status gdn_bind_states(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,const uint64_t *stream_ids,
    const uint32_t *selected_banks,uint32_t count,
    lie_cuda_qwen4exp_gdn_cohort_state *out,
    uint32_t out_capacity,lie_cuda_span destination_convolution,lie_cuda_span destination_recurrent,
    lie_error *e) {
    const unsigned paired=selected_banks==NULL;
    if(!model||!states||!tickets||!stream_ids||!out||
       count<2u||count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||out_capacity<count||
       (uintptr_t)states%_Alignof(lie_cuda_qwen_state *)||
       (uintptr_t)tickets%_Alignof(lie_cuda_qwen_state_ticket)||
       (uintptr_t)stream_ids%_Alignof(uint64_t)||
       (uintptr_t)out%_Alignof(lie_cuda_qwen4exp_gdn_cohort_state))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp shared GDN cohort state arguments");
    const uint64_t state_bytes=(uint64_t)count*sizeof(*states);
    const uint64_t ticket_bytes=(uint64_t)count*sizeof(*tickets);
    const uint64_t id_bytes=(uint64_t)count*sizeof(*stream_ids);
    const uint64_t bank_selector_count=(uint64_t)count*LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS;
    if(bank_selector_count>SIZE_MAX/sizeof(*selected_banks))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp shared GDN bank selector extent overflows");
    const uint64_t bank_bytes=paired?0:bank_selector_count*sizeof(*selected_banks);
    const uint64_t out_bytes=(uint64_t)count*sizeof(*out);
    if(!valid_host(states,state_bytes,_Alignof(lie_cuda_qwen_state *))||
       !valid_host(tickets,ticket_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       !valid_host(stream_ids,id_bytes,_Alignof(uint64_t))||
       (!paired&&!valid_host(selected_banks,bank_bytes,_Alignof(uint32_t)))||
       !valid_host(out,out_bytes,_Alignof(lie_cuda_qwen4exp_gdn_cohort_state)))
        return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort metadata extent overflows");
    const lie_cuda_span input_spans[]={
        {(void *)states,state_bytes},{(void *)tickets,ticket_bytes},
        {(void *)stream_ids,id_bytes},{(void *)selected_banks,bank_bytes}};
    for(uint32_t i=0;i<4u;++i)
        if(span_overlap(input_spans[i],(lie_cuda_span){out,out_bytes}))
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort output overlaps its input metadata");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||profile->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       profile->recurrent_layers>LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS)
        return fail(e,LIE_INVALID,"Qwen4Exp model has unsupported shared GDN cohort geometry");

    lie_cuda_qwen4exp_gdn_cohort_state staged[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    memset(staged,0,sizeof(staged));
    lie_qwen_mlx_config expected;
    lie_status s=lie_qwen4exp_state_config(model,&expected,e);if(s!=LIE_OK)return s;
    uint32_t recurrent_count=0;void *stream=NULL;
    const uint64_t recurrent_bytes=(uint64_t)expected.value_heads*expected.key_dim*
        expected.value_dim*sizeof(float);
    const uint64_t convolution_bytes=3u*(2u*expected.key_heads+expected.value_heads)*
        expected.key_dim*sizeof(uint16_t);
    for(uint32_t layer=0;layer<LIE_QWEN4EXP_Q2_LAYERS;++layer) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,layer);
        if(!fact)return fail(e,LIE_INVALID,"Qwen4Exp shared GDN schedule is incomplete");
        if(fact->kind==LIE_QWEN4EXP_RECURRENT)++recurrent_count;
        else if(fact->kind!=LIE_QWEN4EXP_QSA_ATTENTION)
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN schedule has an unsupported layer");
    }
    if(recurrent_count!=profile->recurrent_layers)
        return fail(e,LIE_INVALID,"Qwen4Exp shared GDN count differs from model metadata");

    lie_cuda_span *final_convolution=destination_convolution.data;
    lie_cuda_span *final_recurrent=destination_recurrent.data;
    if(paired) {
        const uint64_t bytes=(uint64_t)count*recurrent_count*sizeof(lie_cuda_span);
        const lie_cuda_span scratch[]={destination_convolution,destination_recurrent};
        for(unsigned i=0;i<2;++i) {
            if(scratch[i].bytes!=bytes||!valid_host(scratch[i].data,bytes,_Alignof(lie_cuda_span))||
               span_overlap(scratch[i],(lie_cuda_span){out,out_bytes}))
                return fail(e,LIE_INVALID,"Invalid paired Qwen4Exp GDN destination metadata");
            for(unsigned j=0;j<3;++j)if(span_overlap(scratch[i],input_spans[j]))
                return fail(e,LIE_INVALID,"Qwen4Exp GDN destination metadata aliases an input");
        }
        if(span_overlap(scratch[0],scratch[1]))
            return fail(e,LIE_INVALID,"Paired Qwen4Exp GDN destination metadata overlaps");
    }

    for(uint32_t slot=0;slot<count;++slot) {
        if(!states[slot]||tickets[slot].owner!=states[slot]||!tickets[slot].generation||
           !stream_ids[slot])
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort contains an invalid State ticket or stream ID");
        for(uint32_t prior=0;prior<slot;++prior)
            if(stream_ids[prior]==stream_ids[slot])
                return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort stream IDs must be unique");
        lie_cuda_qwen_state_status status;
        s=lie_cuda_qwen_state_snapshot(states[slot],&status,e);if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_view view;
        s=lie_cuda_qwen_state_borrow(states[slot],&view,e);if(s!=LIE_OK)return s;
        const lie_qwen_mlx_config *actual=NULL;
        const lie_cuda_qwen_state_options *options=NULL;
        s=lie_cuda_qwen_state_configuration(states[slot],&actual,&options,e);
        if(s!=LIE_OK)return s;
        if(!actual||!options||!same_state_config(actual,&expected)||
           status.phase!=LIE_QWEN_STATE_ACTIVE||status.generation!=tickets[slot].generation||
           !status.rows||(paired&&status.rows!=1u)||status.current>1u||status.rows>options->max_rows||
           !view.stream||!view.layers||view.rows!=status.rows||
           view.current!=status.current)
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN State is stale or has incompatible geometry");
        if(slot==0u)stream=view.stream;
        else if(stream!=view.stream)
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort must use one ordered CUDA queue");

        uint32_t ordinal=0;
        for(uint32_t layer=0;layer<LIE_QWEN4EXP_Q2_LAYERS;++layer) {
            const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,layer);
            if(fact->kind!=LIE_QWEN4EXP_RECURRENT)continue;
            const uint32_t bank=paired?status.current:
                selected_banks[(uint64_t)slot*LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS+ordinal];
            if(bank>1u)
                return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort selected bank is outside its two-bank state");
            const lie_cuda_qwen_layer_state *state_layer=&view.layers[layer];
            lie_cuda_span recurrent=state_layer->recurrent[bank];
            lie_cuda_span convolution=state_layer->convolution[bank];
            if(!span_has(recurrent,recurrent_bytes)||
               !span_has(convolution,convolution_bytes)||
               span_overlap(recurrent,convolution))
                return fail(e,LIE_INVALID,"Qwen4Exp shared GDN selected state banks are invalid");
            staged[slot].recurrent[ordinal]=recurrent;
            staged[slot].convolution[ordinal]=convolution;
            if(paired) {
                final_recurrent[(uint64_t)ordinal*count+slot]=state_layer->recurrent[1u-bank];
                final_convolution[(uint64_t)ordinal*count+slot]=state_layer->convolution[1u-bank];
            }
            ++ordinal;
        }
        if(ordinal!=recurrent_count)
            return fail(e,LIE_INVALID,"Qwen4Exp shared GDN State bank count differs from model metadata");
        staged[slot].pending=(lie_cuda_gdn_pending_state){stream_ids[slot],
            {staged[slot].convolution,(uint64_t)ordinal*sizeof(lie_cuda_span)},
            {staged[slot].recurrent,(uint64_t)ordinal*sizeof(lie_cuda_span)}};
    }

    /* The shared pending owner retains every selected bank for every slot.
     * Reject cross-slot aliases before publishing any HOST pointer table. */
    const uint32_t bank_count=count*recurrent_count;
    for(uint32_t i=0;i<bank_count;++i) {
        const uint32_t si=i/recurrent_count,li=i%recurrent_count;
        const lie_cuda_span a[]={staged[si].convolution[li],staged[si].recurrent[li]};
        for(uint32_t j=0;j<i;++j) {
            const uint32_t sj=j/recurrent_count,lj=j%recurrent_count;
            const lie_cuda_span b[]={staged[sj].convolution[lj],staged[sj].recurrent[lj]};
            for(uint32_t x=0;x<2u;++x)for(uint32_t y=0;y<2u;++y)
                if(span_overlap(a[x],b[y]))
                    return fail(e,LIE_INVALID,"Qwen4Exp shared GDN cohort State banks overlap across slots or layers");
        }
    }
    memcpy(out,staged,(size_t)count*sizeof(*out));
    for(uint32_t slot=0;slot<count;++slot) {
        out[slot].pending.convolution.data=out[slot].convolution;
        out[slot].pending.recurrent.data=out[slot].recurrent;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gdn_cohort_bind_states(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,const uint64_t *stream_ids,
    const uint32_t *selected_banks,uint32_t count,lie_cuda_qwen4exp_gdn_cohort_state *out,
    uint32_t out_capacity,lie_error *e) {
    if(!selected_banks)return fail(e,LIE_INVALID,"Missing Qwen4Exp GDN bank selectors");
    return gdn_bind_states(model,states,tickets,stream_ids,selected_banks,count,out,out_capacity,
                           (lie_cuda_span){0},(lie_cuda_span){0},e);
}

static lie_status gdn_cohort_begin(
    lie_pending_rows *core,lie_cuda_gdn_cycle *cycle,
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *state_tickets,const uint64_t *stream_ids,
    const uint32_t *selected_banks,uint32_t count,
    lie_cuda_qwen4exp_gdn_cohort_state *out,uint32_t out_capacity,
    lie_cuda_span destination_convolution,lie_cuda_span destination_recurrent,
    lie_pending_rows_ticket *ticket,lie_error *e) {
    const unsigned paired=selected_banks==NULL;
    if(!core||!cycle||!model||!states||!state_tickets||!stream_ids||
       (!paired&&(!out||out_capacity<count))||!ticket||count<2u||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||
       !valid_host(ticket,sizeof(*ticket),_Alignof(lie_pending_rows_ticket))||
       (!paired&&span_overlap((lie_cuda_span){ticket,sizeof(*ticket)},
           (lie_cuda_span){out,(uint64_t)count*sizeof(*out)}))||
       span_overlap((lie_cuda_span){ticket,sizeof(*ticket)},destination_convolution)||
       span_overlap((lie_cuda_span){ticket,sizeof(*ticket)},destination_recurrent))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp shared GDN cohort begin arguments");
    lie_cuda_qwen4exp_gdn_cohort_state staged[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_cuda_gdn_pending_state pending_states[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_status s=gdn_bind_states(model,states,
        state_tickets,stream_ids,selected_banks,count,staged,
        LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS,destination_convolution,destination_recurrent,e);
    if(s!=LIE_OK)return s;
    lie_pending_rows_options options;
    s=lie_pending_rows_configuration(core,&options,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||options.max_streams<count||options.layers!=profile->recurrent_layers)
        return fail(e,LIE_INVALID,"Qwen4Exp shared GDN core differs from model cohort geometry");
    lie_pending_rows_input inputs[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t total_rows=0;
    for(uint32_t slot=0;slot<count;++slot) {
        lie_cuda_qwen_state_status status;
        s=lie_cuda_qwen_state_snapshot(states[slot],&status,e);if(s!=LIE_OK)return s;
        if(status.phase!=LIE_QWEN_STATE_ACTIVE||
           status.generation!=state_tickets[slot].generation||!status.rows||
           status.rows>options.max_rows-total_rows)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp GDN cohort exceeds aggregate pending-row capacity");
        inputs[slot]=(lie_pending_rows_input){stream_ids[slot],status.rows};
        pending_states[slot]=staged[slot].pending;
        total_rows+=status.rows;
    }
    lie_pending_rows_ticket pending={0};
    s=lie_pending_rows_begin(core,inputs,count,&pending,e);if(s!=LIE_OK)return s;
    *ticket=pending;
    const lie_cuda_span inputs_span={pending_states,(uint64_t)count*sizeof(pending_states[0])};
    s=paired?lie_cuda_gdn_cycle_begin_paired(cycle,pending,inputs_span,destination_convolution,destination_recurrent,e):
        lie_cuda_gdn_cycle_begin(cycle,pending,inputs_span,e);
    if(s!=LIE_OK) {
        lie_error original={0},cleanup={0};if(e)original=*e;
        lie_status aborted=lie_cuda_gdn_cycle_abort(cycle,pending,&cleanup);
        if(e)*e=aborted==LIE_OK?original:cleanup;
        return aborted==LIE_OK?s:aborted;
    }
    if(paired)return LIE_OK;
    memcpy(out,staged,(size_t)count*sizeof(*out));
    for(uint32_t slot=0;slot<count;++slot) {
        out[slot].pending.convolution.data=out[slot].convolution;
        out[slot].pending.recurrent.data=out[slot].recurrent;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gdn_cohort_begin(
    lie_pending_rows *core,lie_cuda_gdn_cycle *cycle,
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *state_tickets,const uint64_t *stream_ids,
    const uint32_t *selected_banks,uint32_t count,lie_cuda_qwen4exp_gdn_cohort_state *out,
    uint32_t out_capacity,lie_pending_rows_ticket *ticket,lie_error *e) {
    if(!selected_banks)return fail(e,LIE_INVALID,"Missing Qwen4Exp GDN bank selectors");
    return gdn_cohort_begin(core,cycle,model,states,state_tickets,stream_ids,selected_banks,count,
        out,out_capacity,(lie_cuda_span){0},(lie_cuda_span){0},ticket,e);
}

lie_status lie_cuda_qwen4exp_gdn_cohort_begin_paired(
    lie_pending_rows *core,lie_cuda_gdn_cycle *cycle,const lie_qwen4exp_gguf *model,
    lie_cuda_qwen_state *const *states,const lie_cuda_qwen_state_ticket *state_tickets,
    const uint64_t *stream_ids,uint32_t count,lie_cuda_span destination_convolution,
    lie_cuda_span destination_recurrent,lie_pending_rows_ticket *ticket,lie_error *e) {
    return gdn_cohort_begin(core,cycle,model,states,state_tickets,stream_ids,NULL,count,NULL,0,
                           destination_convolution,destination_recurrent,ticket,e);
}

lie_status lie_cuda_qwen4exp_gdn_cohort_bind_layers(
    const lie_qwen4exp_gguf *model,lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_gdn_multi_binding *bindings,
    uint32_t binding_capacity,lie_error *e) {
    const lie_qwen4exp_config *profile=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!model||!cycle||!ticket.owner||!ticket.generation||!profile||!layers||
       layer_count!=LIE_QWEN4EXP_Q2_LAYERS||
       profile->trunk_layers!=layer_count||
       profile->recurrent_layers!=LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS||
       !bindings||binding_capacity<profile->recurrent_layers||
       !valid_host(layers,(uint64_t)layer_count*sizeof(*layers),
           _Alignof(lie_cuda_qwen4exp_decoder_layer))||
       !valid_host(bindings,(uint64_t)profile->recurrent_layers*sizeof(*bindings),
           _Alignof(lie_cuda_qwen4exp_gdn_multi_binding))||
       span_overlap((lie_cuda_span){layers,(uint64_t)layer_count*sizeof(*layers)},
           (lie_cuda_span){bindings,(uint64_t)profile->recurrent_layers*sizeof(*bindings)}))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp GDN cohort layer binding arguments");

    lie_cuda_qwen4exp_gdn_multi_binding staged[LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args *ops[LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    uint32_t ordinal=0;void *stream=NULL;
    for(uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,i);
        if(!fact||fact->kind!=layers[i].kind||
           layers[i].abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
           layers[i].struct_bytes!=sizeof(layers[i]))
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort layer schedule differs from model metadata");
        if(fact->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            lie_cuda_qwen4exp_attention_layer_args *op=layers[i].operation.attention;
            if(!op||(uintptr_t)op%_Alignof(lie_cuda_qwen4exp_attention_layer_args)||
               op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
               op->struct_bytes!=sizeof(*op)||
               span_overlap((lie_cuda_span){op,sizeof(*op)},
                   (lie_cuda_span){bindings,
                       (uint64_t)profile->recurrent_layers*sizeof(*bindings)}))
                return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort attention descriptor is invalid or aliased");
            continue;
        }
        if(fact->kind!=LIE_QWEN4EXP_RECURRENT)
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort contains an unsupported layer kind");
        lie_cuda_qwen4exp_recurrent_layer_args *op=layers[i].operation.recurrent;
        if(!op||(uintptr_t)op%_Alignof(lie_cuda_qwen4exp_recurrent_layer_args)||
           op->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
           op->struct_bytes!=sizeof(*op)||ordinal>=profile->recurrent_layers)
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort recurrent descriptor is invalid");
        lie_cuda_qwen4exp_gdn_args *g=&op->recurrent;
        const lie_cuda_span weights[]={g->convolution.encoded,g->a_log.encoded,
            g->dt_bias.encoded,g->norm.encoded};
        for(uint32_t w=0;w<4u;++w)
            if(!weights[w].bytes||!span_has(weights[w],weights[w].bytes))
                return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort requires every original layer weight");
        if(!g->stream||!isfinite(g->gdn.epsilon)||g->gdn.epsilon<=0.0f)
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort layer has invalid stream or epsilon");
        if(!stream)stream=g->stream;
        else if(stream!=g->stream)
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort layers use different CUDA streams");
        lie_cuda_span op_span={op,sizeof(*op)};
        if(span_overlap(op_span,(lie_cuda_span){bindings,
            (uint64_t)profile->recurrent_layers*sizeof(*bindings)}))
            return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort bindings alias recurrent descriptors");
        for(uint32_t prior=0;prior<ordinal;++prior)
            if(ops[prior]==op)
                return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort repeats a recurrent descriptor");
        ops[ordinal]=op;
        staged[ordinal]=(lie_cuda_qwen4exp_gdn_multi_binding){
            .abi_version=LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI,
            .struct_bytes=sizeof(staged[ordinal]),.cycle_layer=ordinal,
            .owner=cycle,.ticket=ticket,
            .weights={.conv_w=g->convolution.encoded,.a_log=g->a_log.encoded,
                .dt_bias=g->dt_bias.encoded,.norm_w=g->norm.encoded,
                .epsilon=g->gdn.epsilon,.convention=g->gdn.convention}};
        ++ordinal;
    }
    if(ordinal!=profile->recurrent_layers)
        return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort recurrent count differs from model metadata");
    memcpy(bindings,staged,(size_t)ordinal*sizeof(*bindings));
    for(uint32_t i=0;i<layer_count;++i)
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            uint32_t layer_ordinal=0;
            for(uint32_t j=0;j<i;++j)
                if(layers[j].kind==LIE_QWEN4EXP_RECURRENT)++layer_ordinal;
            layers[i].operation.recurrent->multi_cycle=&bindings[layer_ordinal];
        }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_qsa_cohort_bind_tables(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_attn_multi_binding *bindings,uint32_t binding_capacity,
    lie_cuda_attn_multi_storage_binding *storage,uint32_t storage_capacity,
    lie_row_tables_segment *segments,uint32_t segment_capacity,
    lie_row_pointer_loan *loans,uint32_t loan_capacity,
    lie_cuda_span *positions,uint32_t position_capacity,
    uint32_t *capacities,uint32_t capacity_capacity,
    lie_row_tables_span host_ints,lie_row_tables_span host_pointers,
    lie_cuda_span device_ints,lie_cuda_span device_pointers,
    lie_cuda_span device_capacities,lie_row_tables_info *out_info,lie_error *e) {
    if(!model||!states||!tickets||count<2u||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!bindings||!storage||
       !segments||!loans||!positions||!capacities||!out_info)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort table arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||profile->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       !profile->full_attention_layers||profile->full_attention_layers>12u)
        return fail(e,LIE_INVALID,"Qwen4Exp model has unsupported QSA cohort geometry");
    const uint64_t state_bytes=(uint64_t)count*sizeof(*states);
    const uint64_t ticket_bytes=(uint64_t)count*sizeof(*tickets);
    const uint64_t segment_bytes=(uint64_t)count*sizeof(*segments);
    const uint64_t binding_bytes=(uint64_t)profile->full_attention_layers*sizeof(*bindings);
    const uint64_t storage_bytes=(uint64_t)profile->full_attention_layers*sizeof(*storage);
    const uint64_t loan_count=(uint64_t)count*profile->full_attention_layers*6u;
    const uint64_t loan_bytes=loan_count*sizeof(*loans);
    const uint64_t position_bytes=(uint64_t)count*sizeof(*positions);
    const uint64_t capacity_bytes=(uint64_t)count*sizeof(*capacities);
    if(loan_count>SIZE_MAX/sizeof(*loans)||
       binding_capacity<profile->full_attention_layers||
       storage_capacity<profile->full_attention_layers||segment_capacity<count||
       loan_capacity<loan_count||position_capacity<count||capacity_capacity<count||
       !valid_host(states,state_bytes,_Alignof(lie_cuda_qwen_state *))||
       !valid_host(tickets,ticket_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       !valid_host(bindings,binding_bytes,_Alignof(lie_cuda_attn_multi_binding))||
       !valid_host(storage,storage_bytes,_Alignof(lie_cuda_attn_multi_storage_binding))||
       !valid_host(segments,segment_bytes,_Alignof(lie_row_tables_segment))||
       !valid_host(loans,loan_bytes,_Alignof(lie_row_pointer_loan))||
       !valid_host(positions,position_bytes,_Alignof(lie_cuda_span))||
       !valid_host(capacities,capacity_bytes,_Alignof(uint32_t))||
       !valid_host(out_info,sizeof(*out_info),_Alignof(lie_row_tables_info)))
        return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort table array extent or alignment is invalid");

    lie_cuda_span metadata[]={
        {(void *)states,state_bytes},{(void *)tickets,ticket_bytes},
        {(void *)bindings,binding_bytes},{(void *)storage,storage_bytes},
        {(void *)segments,segment_bytes},{(void *)loans,loan_bytes},
        {(void *)positions,position_bytes},{(void *)capacities,capacity_bytes},
        {(void *)out_info,sizeof(*out_info)}};
    for(uint32_t i=0;i<sizeof(metadata)/sizeof(metadata[0]);++i)
        for(uint32_t j=0;j<i;++j)if(span_overlap(metadata[i],metadata[j]))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort metadata arrays overlap");
    const lie_cuda_span host_outputs[]={
        {(void *)host_ints.data,host_ints.bytes},
        {(void *)host_pointers.data,host_pointers.bytes}};
    for(uint32_t i=0;i<2u;++i) {
        if(!host_outputs[i].data||!host_outputs[i].bytes)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort HOST table output is missing");
        for(uint32_t j=0;j<sizeof(metadata)/sizeof(metadata[0]);++j)
            if(span_overlap(host_outputs[i],metadata[j]))
                return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort HOST tables overlap metadata");
        if(i&&span_overlap(host_outputs[0],host_outputs[1]))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort HOST integer and pointer tables overlap");
    }
    if(!device_ints.data||!device_pointers.data||!device_capacities.data||
       !device_ints.bytes||!device_pointers.bytes||
       device_capacities.bytes!=(uint64_t)count*sizeof(uint32_t)||
       (uintptr_t)device_ints.data%_Alignof(uint32_t)||
       (uintptr_t)device_pointers.data%_Alignof(uint64_t)||
       (uintptr_t)device_capacities.data%_Alignof(uint32_t)||
       span_overlap(device_ints,device_pointers)||
       span_overlap(device_ints,device_capacities)||
       span_overlap(device_pointers,device_capacities))
        return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort DEVICE table loans are invalid or overlapping");

    lie_row_tables_segment staged_segments[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_row_pointer_loan staged_loans[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS*12u*6u];
    lie_cuda_span staged_positions[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t staged_capacities[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t ordinal=0,common_bits=UINT32_MAX;void *common_stream=NULL;
    for(uint32_t slot=0;slot<count;++slot) {
        if(!states[slot]||tickets[slot].owner!=states[slot]||!tickets[slot].generation)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort contains an invalid State ticket");
        for(uint32_t prior=0;prior<slot;++prior)if(states[prior]==states[slot])
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort repeats a request State");
        lie_cuda_qwen_state_status state;
        lie_status s=lie_cuda_qwen_state_snapshot(states[slot],&state,e);if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_view view;
        s=lie_cuda_qwen_state_borrow(states[slot],&view,e);if(s!=LIE_OK)return s;
        const lie_qwen_mlx_config *config=NULL;
        const lie_cuda_qwen_state_options *options=NULL;
        s=lie_cuda_qwen_state_configuration(states[slot],&config,&options,e);
        if(s!=LIE_OK)return s;
        lie_qwen_mlx_config expected;
        s=lie_qwen4exp_state_config(model,&expected,e);if(s!=LIE_OK)return s;
        if(!config||!options||!same_state_config(config,&expected)||
           state.phase!=LIE_QWEN_STATE_ACTIVE||state.generation!=tickets[slot].generation||
           !state.rows||state.current>1u||state.position>profile->context_length||
           state.rows>profile->context_length-state.position||
           state.rows>options->max_rows||!view.layers||!view.stream||
           view.rows!=state.rows||view.current!=state.current||
           !span_has(view.position,sizeof(uint32_t)))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort State is stale or outside model context");
        if(!slot)common_stream=view.stream;
        else if(view.stream!=common_stream)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort States use different CUDA queues");
        if(common_bits==UINT32_MAX)common_bits=options->kv_bits;
        else if(common_bits!=options->kv_bits)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort slots use different cache encodings");
        uint32_t cache_capacity=0;
        s=lie_cuda_qwen_state_cache_capacity(states[slot],&cache_capacity,e);
        if(s!=LIE_OK)return s;
        if(cache_capacity<state.position+state.rows||
           cache_capacity>profile->context_length)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort cache does not cover its active window");
        staged_positions[slot]=view.position;
        staged_capacities[slot]=cache_capacity;
        ordinal=0;
        for(uint32_t layer=0;layer<LIE_QWEN4EXP_Q2_LAYERS;++layer) {
            const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,layer);
            if(!fact)return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort model schedule is incomplete");
            if(fact->kind!=LIE_QWEN4EXP_QSA_ATTENTION)continue;
            const lie_cuda_qwen_layer_state *state_layer=&view.layers[layer];
            if(!cache_geometry(state_layer,options->kv_bits,cache_capacity))
                return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort cache planes differ from original model geometry");
            const lie_cuda_span fields[]={state_layer->k,state_layer->v,
                state_layer->k_scales,state_layer->v_scales,
                state_layer->index_keys,state_layer->pooled};
            for(uint32_t field=0;field<6u;++field) {
                if(!options->kv_bits&&(field==2u||field==3u)) {
                    staged_loans[((uint64_t)slot*profile->full_attention_layers+ordinal)*6u+field]=
                        (lie_row_pointer_loan){0};
                    continue;
                }
                if(!span_has(fields[field],fields[field].bytes)||
                   (uintptr_t)fields[field].data>INT64_MAX)
                    return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort cache loan address is invalid");
                staged_loans[((uint64_t)slot*profile->full_attention_layers+ordinal)*6u+field]=
                    (lie_row_pointer_loan){(uint64_t)(uintptr_t)fields[field].data,
                        fields[field].bytes};
            }
            ++ordinal;
        }
        if(ordinal!=profile->full_attention_layers)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort attention count differs from model metadata");
        staged_segments[slot]=(lie_row_tables_segment){
            .first=state.position,.rows=state.rows,
            .pointers={(void *)(staged_loans+(uint64_t)slot*profile->full_attention_layers*6u),
                (uint64_t)profile->full_attention_layers*6u*sizeof(lie_row_pointer_loan)}};
    }
    lie_row_tables_args args={.abi_version=LIE_ROW_TABLES_ABI,
        .struct_bytes=sizeof(args),.streams=count,
        .layers=profile->full_attention_layers,.pointer_fields=6u,
        .pointer_alignment=16u,
        .segments={(void *)staged_segments,(uint64_t)count*sizeof(staged_segments[0])}};
    lie_row_tables_info planned={0};
    lie_status s=lie_row_tables_layout(&args,&planned,e);if(s!=LIE_OK)return s;
    const uint64_t device_int_bytes=planned.i32_bytes;
    const uint64_t device_pointer_bytes=planned.i64_bytes;
    if(host_ints.bytes<device_int_bytes||host_pointers.bytes<device_pointer_bytes||
       device_ints.bytes<device_int_bytes||device_pointers.bytes<device_pointer_bytes||
       (uintptr_t)host_ints.data%_Alignof(uint32_t)||
       (uintptr_t)host_pointers.data%_Alignof(uint64_t)||
       device_ints.bytes>UINTPTR_MAX-(uintptr_t)device_ints.data||
       device_pointers.bytes>UINTPTR_MAX-(uintptr_t)device_pointers.data||
       device_capacities.bytes>UINTPTR_MAX-(uintptr_t)device_capacities.data)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA cohort table upload buffers do not cover the packed layout");
    lie_row_tables_info packed={0};
    s=lie_row_tables_pack(&args,host_ints,host_pointers,(lie_row_tables_span){0},&packed,e);
    if(s!=LIE_OK)return s;

    memcpy(segments,staged_segments,(size_t)count*sizeof(*segments));
    memcpy(loans,staged_loans,(size_t)loan_count*sizeof(*loans));
    memcpy(positions,staged_positions,(size_t)count*sizeof(*positions));
    memcpy(capacities,staged_capacities,(size_t)count*sizeof(*capacities));
    for(uint32_t slot=0;slot<count;++slot)
        segments[slot].pointers.data=loans+(uint64_t)slot*profile->full_attention_layers*6u;
    lie_row_tables_args output_args={.abi_version=LIE_ROW_TABLES_ABI,
        .struct_bytes=sizeof(output_args),.streams=count,
        .layers=profile->full_attention_layers,.pointer_fields=6u,
        .pointer_alignment=16u,
        .segments={(void *)segments,segment_bytes}};
    for(uint32_t layer=0;layer<profile->full_attention_layers;++layer) {
        bindings[layer]=(lie_cuda_attn_multi_binding){
            .abi_version=LIE_CUDA_ATTN_MULTI_BINDING_ABI,
            .struct_bytes=sizeof(bindings[layer]),.layer=layer,
            .tables=output_args,.device_ints=device_ints,
            .device_pointers=device_pointers,
            .positions={(void *)positions,position_bytes}};
        storage[layer]=(lie_cuda_attn_multi_storage_binding){
            .abi_version=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI,
            .struct_bytes=sizeof(storage[layer]),.binding=&bindings[layer],
            .capacities={(void *)capacities,capacity_bytes},
            .device_capacities=device_capacities};
    }
    *out_info=packed;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_qsa_cohort_bind_layers(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_attn_multi_storage_binding *storage,
    uint32_t storage_count,uint32_t streams,lie_error *e) {
    const lie_qwen4exp_config *profile=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!model||!profile||!layers||!storage||
       layer_count!=LIE_QWEN4EXP_Q2_LAYERS||profile->trunk_layers!=layer_count||
       storage_count!=profile->full_attention_layers||!storage_count||
       storage_count>12u||streams<2u||streams>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||
       !valid_host(layers,(uint64_t)layer_count*sizeof(*layers),
           _Alignof(lie_cuda_qwen4exp_decoder_layer))||
       !valid_host(storage,(uint64_t)storage_count*sizeof(*storage),
           _Alignof(lie_cuda_attn_multi_storage_binding))||
       span_overlap((lie_cuda_span){layers,(uint64_t)layer_count*sizeof(*layers)},
           (lie_cuda_span){storage,(uint64_t)storage_count*sizeof(*storage)}))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort layer binding arguments");

    lie_cuda_qwen4exp_attention_layer_args *ops[12];
    lie_cuda_attn_multi_storage_binding *selected[12];
    uint32_t ordinal=0;
    for(uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,i);
        if(!fact||fact->kind!=layers[i].kind||
           layers[i].abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
           layers[i].struct_bytes!=sizeof(layers[i]))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort layer order differs from model metadata");
        if(fact->kind==LIE_QWEN4EXP_RECURRENT)continue;
        if(fact->kind!=LIE_QWEN4EXP_QSA_ATTENTION||ordinal>=storage_count)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort contains an unsupported layer kind");
        lie_cuda_qwen4exp_attention_layer_args *op=layers[i].operation.attention;
        lie_cuda_attn_multi_storage_binding *binding=&storage[ordinal];
        if(!op||(uintptr_t)op%_Alignof(lie_cuda_qwen4exp_attention_layer_args)||
           op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
           op->struct_bytes!=sizeof(*op)||
           binding->abi_version!=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI||
           binding->struct_bytes!=sizeof(*binding)||!binding->binding||
           binding->binding->abi_version!=LIE_CUDA_ATTN_MULTI_BINDING_ABI||
           binding->binding->struct_bytes!=sizeof(*binding->binding)||
           binding->binding->layer!=ordinal||
           binding->binding->tables.abi_version!=LIE_ROW_TABLES_ABI||
           binding->binding->tables.streams!=streams||
           binding->binding->tables.layers!=storage_count||
           binding->binding->tables.pointer_fields!=6u||
           binding->binding->device_ints.data==NULL||
           binding->binding->device_pointers.data==NULL||
           binding->capacities.data==NULL||binding->device_capacities.data==NULL)
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA per-layer cohort storage binding");
        lie_row_tables_info info={0};
        lie_status s=lie_row_tables_layout(&binding->binding->tables,&info,e);
        if(s!=LIE_OK)return s;
        const uint64_t capacity_bytes=(uint64_t)streams*sizeof(uint32_t);
        if(binding->binding->device_ints.bytes<info.i32_bytes||
           binding->binding->device_pointers.bytes<info.i64_bytes||
           binding->capacities.bytes<capacity_bytes||
           binding->device_capacities.bytes<capacity_bytes||
           binding->binding->positions.bytes<(uint64_t)streams*sizeof(lie_cuda_span))
            return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA device tables do not cover the active cohort");
        lie_cuda_span storage_span={binding,sizeof(*binding)};
        lie_cuda_span op_span={op,sizeof(*op)};
        if(span_overlap(storage_span,op_span)||
           span_overlap(storage_span,(lie_cuda_span){layers,
               (uint64_t)layer_count*sizeof(*layers)}))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA storage aliases the graph descriptors");
        for(uint32_t prior=0;prior<ordinal;++prior)
            if(ops[prior]==op||selected[prior]==binding||
               selected[prior]->binding==binding->binding)
                return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort repeats a layer/storage binding");
        ops[ordinal]=op;selected[ordinal]=binding;++ordinal;
    }
    if(ordinal!=storage_count)
        return fail(e,LIE_INVALID,"Qwen4Exp QSA layer count differs from model metadata");
    for(uint32_t i=0;i<ordinal;++i)ops[i]->multi_storage=selected[i];
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_cohort_inputs_build(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    int32_t *joined_ids,uint32_t joined_id_capacity,
    uint32_t *joined_ple_ids,uint32_t joined_ple_capacity,
    uint32_t *ple_row_scratch,uint32_t ple_scratch_capacity,
    uint32_t *out_rows,uint32_t *out_ple_count,lie_error *e) {
    if(!model||!states||!tickets||count<2u||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!joined_ids||
       !joined_ple_ids||!ple_row_scratch||!out_rows||!out_ple_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined input arguments");
    const uint64_t state_bytes=(uint64_t)count*sizeof(*states);
    const uint64_t ticket_bytes=(uint64_t)count*sizeof(*tickets);
    if(!valid_host(states,state_bytes,_Alignof(lie_cuda_qwen_state *))||
       !valid_host(tickets,ticket_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       !valid_host(out_rows,sizeof(*out_rows),_Alignof(uint32_t))||
       !valid_host(out_ple_count,sizeof(*out_ple_count),_Alignof(uint32_t))||
       out_rows==out_ple_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined input metadata spans");
    lie_qwen_ngram_options ngram;
    lie_status s=lie_qwen4exp_ngram_options(model,&ngram,e);if(s!=LIE_OK)return s;
    if(ngram.order<2u||ngram.order>LIE_QWEN4EXP_NGRAM_ORDER||
       !ngram.heads_per_order)
        return fail(e,LIE_INVALID,"Qwen4Exp joined input has invalid PLE hash geometry");
    const uint32_t heads=(ngram.order-1u)*ngram.heads_per_order;
    lie_cuda_qwen_state_view views[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_cuda_qwen_state_status snapshots[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t total_rows=0,total_ple=0;void *common_stream=NULL;
    for(uint32_t slot=0;slot<count;++slot) {
        if(!states[slot]||tickets[slot].owner!=states[slot]||!tickets[slot].generation)
            return fail(e,LIE_INVALID,"Qwen4Exp joined input has a stale State ticket");
        for(uint32_t prior=0;prior<slot;++prior)if(states[prior]==states[slot])
            return fail(e,LIE_INVALID,"Qwen4Exp joined inputs repeat a State owner");
        s=lie_cuda_qwen_state_snapshot(states[slot],&snapshots[slot],e);
        if(s!=LIE_OK)return s;
        const lie_cuda_qwen_state_status *st=&snapshots[slot];
        if(st->phase!=LIE_QWEN_STATE_ACTIVE||st->generation!=tickets[slot].generation||
           !st->rows||st->rows>65535u-total_rows||
           (uint64_t)st->rows*heads>UINT32_MAX-total_ple)
            return fail(e,LIE_INVALID,"Qwen4Exp joined input State is not an active bounded window");
        s=lie_cuda_qwen_state_borrow(states[slot],&views[slot],e);
        if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_view *v=&views[slot];
        const uint64_t token_bytes=(uint64_t)st->rows*sizeof(int32_t);
        const uint64_t history_bytes=(uint64_t)(ngram.order-1u)*sizeof(int32_t);
        if(!v->stream||!v->tokens||v->rows!=st->rows||
           v->history_tokens!=ngram.order-1u||!v->history||
           !valid_host(v->tokens,token_bytes,_Alignof(int32_t))||
           !valid_host(v->history,history_bytes,_Alignof(int32_t)))
            return fail(e,LIE_INVALID,"Qwen4Exp joined input State token/history view is incomplete");
        if(!slot)common_stream=v->stream;
        else if(v->stream!=common_stream)
            return fail(e,LIE_INVALID,"Qwen4Exp joined input States use different CUDA queues");
        total_rows+=st->rows;total_ple+=st->rows*heads;
    }
    const uint64_t joined_bytes=(uint64_t)total_rows*sizeof(*joined_ids);
    const uint64_t ple_bytes=(uint64_t)total_ple*sizeof(*joined_ple_ids);
    const uint64_t scratch_bytes=(uint64_t)total_ple*sizeof(*ple_row_scratch);
    if(joined_id_capacity<total_rows||joined_ple_capacity<total_ple||
       ple_scratch_capacity<total_ple)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp joined input output capacity is too small");
    if(!valid_host(joined_ids,joined_bytes,_Alignof(int32_t))||
       !valid_host(joined_ple_ids,ple_bytes,_Alignof(uint32_t))||
       !valid_host(ple_row_scratch,scratch_bytes,_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined input buffers");
    lie_cuda_span metadata[]={
        {(void *)states,state_bytes},{(void *)tickets,ticket_bytes},
        {joined_ids,joined_bytes},{joined_ple_ids,ple_bytes},
        {ple_row_scratch,scratch_bytes},{out_rows,sizeof(*out_rows)},
        {out_ple_count,sizeof(*out_ple_count)}};
    for(uint32_t i=0;i<sizeof(metadata)/sizeof(metadata[0]);++i)
        for(uint32_t j=0;j<i;++j)if(span_overlap(metadata[i],metadata[j]))
            return fail(e,LIE_INVALID,"Qwen4Exp joined input buffers overlap");
    for(uint32_t slot=0;slot<count;++slot) {
        const uint64_t token_bytes=(uint64_t)snapshots[slot].rows*sizeof(int32_t);
        const uint64_t history_bytes=(uint64_t)(ngram.order-1u)*sizeof(int32_t);
        lie_cuda_span source_tokens={(void *)views[slot].tokens,token_bytes};
        lie_cuda_span source_history={(void *)views[slot].history,history_bytes};
        for(uint32_t i=2u;i<sizeof(metadata)/sizeof(metadata[0]);++i)
            if(span_overlap(metadata[i],source_tokens)||span_overlap(metadata[i],source_history))
                return fail(e,LIE_INVALID,"Qwen4Exp joined input output aliases State-owned tokens/history");
    }
    uint32_t offset=0;
    for(uint32_t slot=0;slot<count;++slot) {
        uint32_t planned=0,expected=snapshots[slot].rows*heads;
        s=lie_cuda_qwen4exp_ple_rows_plan(model,states[slot],tickets[slot],
            ple_row_scratch+offset,expected,&planned,e);
        if(s!=LIE_OK)return s;
        if(planned!=expected)
            return fail(e,LIE_INVALID,"Qwen4Exp joined PLE planner returned an unexpected row count");
        offset+=planned;
    }
    offset=0;
    for(uint32_t slot=0;slot<count;++slot) {
        uint32_t rows=snapshots[slot].rows;
        memcpy(joined_ids+offset,views[slot].tokens,(size_t)rows*sizeof(*joined_ids));
        offset+=rows;
    }
    memcpy(joined_ple_ids,ple_row_scratch,(size_t)total_ple*sizeof(*joined_ple_ids));
    *out_rows=total_rows;*out_ple_count=total_ple;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_decoder_bind_state_mode(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *ple,uint32_t mode,lie_error *e) {
    if(!model||!state||!layers||!ple||mode>LIE_CUDA_QMM_PREFILL||layer_count!=LIE_QWEN4EXP_Q2_LAYERS||
       ticket.owner!=state||!ticket.generation||
       ple->abi_version!=LIE_CUDA_QWEN4EXP_PLE_ABI||
       ple->struct_bytes!=sizeof(*ple))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp active state binding arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    lie_qwen_mlx_config expected;
    lie_status s=lie_qwen4exp_state_config(model,&expected,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *state_config=NULL;
    const lie_cuda_qwen_state_options *options=NULL;
    s=lie_cuda_qwen_state_configuration(state,&state_config,&options,e);if(s!=LIE_OK)return s;
    if(!profile||!state_config||!same_state_config(state_config,&expected)||!options||
       options->capacity>profile->context_length||!options->max_rows||
       options->rope_axes||profile->trunk_layers!=layer_count||
       profile->ple_layer>=layer_count||expected.ple_count!=1u)
        return fail(e,LIE_INVALID,"Qwen4Exp state owner does not match the validated AR model geometry");
    lie_cuda_qwen_state_status status;
    s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    if(status.phase!=LIE_QWEN_STATE_ACTIVE||status.generation!=ticket.generation||
       !status.rows||status.rows>options->max_rows||status.current>1u||
       status.position>profile->context_length||
       status.rows>profile->context_length-status.position||
       status.position>UINT32_MAX-status.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp state ticket is not the active model window");
    lie_cuda_qwen_state_view view;
    s=lie_cuda_qwen_state_borrow(state,&view,e);if(s!=LIE_OK)return s;
    uint64_t ids_bytes=(uint64_t)status.rows*sizeof(int32_t);
    if(!view.stream||view.current!=status.current||view.rows!=status.rows||
       !view.layers||!view.ple||!span_has(view.position,sizeof(uint32_t))||
       !span_has(view.ids,ids_bytes)||options->capacity<status.position+status.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp state view does not cover the active token window");
    uint32_t cache_capacity=0;
    s=lie_cuda_qwen_state_cache_capacity(state,&cache_capacity,e);if(s!=LIE_OK)return s;
    if(cache_capacity<status.position+status.rows)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp attention cache was not admitted for the active window");

    const uint64_t recurrent_bytes=(uint64_t)expected.value_heads*expected.key_dim*
        expected.value_dim*sizeof(float);
    const uint64_t convolution_bytes=(uint64_t)3u*(2u*expected.key_heads+
        expected.value_heads)*expected.key_dim*sizeof(uint16_t);
    const uint64_t ple_tail_bytes=(uint64_t)(expected.ple_kernel-1u)*
        expected.ngram_size*expected.hc_streams*expected.hidden*sizeof(uint16_t);
    staged_layer *staged=calloc(layer_count,sizeof(*staged));
    if(!staged)return fail(e,LIE_RESOURCE_LIMIT,"Cannot stage Qwen4Exp active state bindings");
    lie_cuda_qwen4exp_ple_args staged_ple=*ple;
    const uint32_t context=status.position+status.rows;
    for(uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,i);
        if(!fact||layers[i].abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
           layers[i].struct_bytes!=sizeof(layers[i])||layers[i].kind!=fact->kind) {
            s=fail(e,LIE_INVALID,"Qwen4Exp state binding differs from the model layer schedule");goto done;
        }
        const lie_cuda_qwen_layer_state *state_layer=&view.layers[i];
        if(fact->kind==LIE_QWEN4EXP_RECURRENT) {
            lie_cuda_qwen4exp_recurrent_layer_args *op=layers[i].operation.recurrent;
            const void *streams[]={op?op->attention_readout.stream:NULL,
                op?op->recurrent.stream:NULL,op?op->recurrent.gdn.stream:NULL,
                op?op->attention_writeback.stream:NULL,op?op->ffn.readout.stream:NULL,
                op?op->ffn.moe.stream:NULL,op?op->ffn.grouped_writeback.stream:NULL};
            if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
               op->struct_bytes!=sizeof(*op)||!streams_match(view.stream,streams,
                   (uint32_t)(sizeof(streams)/sizeof(streams[0])))||
               !span_has(state_layer->recurrent[0],recurrent_bytes)||
               !span_has(state_layer->recurrent[1],recurrent_bytes)||
               !span_has(state_layer->convolution[0],convolution_bytes)||
               !span_has(state_layer->convolution[1],convolution_bytes)) {
                s=fail(e,LIE_INVALID,"Qwen4Exp recurrent layer or state banks are incompatible");goto done;
            }
            staged[i].recurrent=*op;
            lie_cuda_qwen4exp_recurrent_layer_args *r=&staged[i].recurrent;
            r->attention_readout.rows=status.rows;r->recurrent.rows=status.rows;
            r->recurrent.gdn.rows=status.rows;
            r->recurrent.gdn.mode=mode;
            r->attention_readout.mode=mode;r->ffn.readout.mode=mode;r->ffn.moe.mode=mode;
            r->attention_writeback.rows=status.rows;r->ffn.readout.rows=status.rows;
            r->ffn.moe.rows=status.rows;r->ffn.grouped_writeback.rows=status.rows;
            r->ffn.grouped_writeback.expert_output_f32=mode==LIE_CUDA_QMM_DECODE;
            r->attention_writeback.mode=r->ffn.grouped_writeback.mode=mode;
            lie_cuda_gdn_args *g=&r->recurrent.gdn;
            g->buffers[LIE_GDN_STATE_IN]=state_layer->recurrent[status.current];
            g->buffers[LIE_GDN_STATE_OUT]=state_layer->recurrent[1u-status.current];
            g->buffers[LIE_GDN_CONV_IN]=state_layer->convolution[status.current];
            g->buffers[LIE_GDN_CONV_OUT]=state_layer->convolution[1u-status.current];
        } else if(fact->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            lie_cuda_qwen4exp_attention_layer_args *op=layers[i].operation.attention;
            const void *streams[]={op?op->attention_readout.stream:NULL,
                op?op->attention.stream:NULL,op?op->attention.prep.stream:NULL,
                op?op->attention.index.stream:NULL,op?op->attention.selection.stream:NULL,
                op?op->attention.attention.stream:NULL,op?op->attention.gate.stream:NULL,
                op?op->attention_writeback.stream:NULL,op?op->ffn.readout.stream:NULL,
                op?op->ffn.moe.stream:NULL,op?op->ffn.grouped_writeback.stream:NULL};
            if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
               op->struct_bytes!=sizeof(*op)||!streams_match(view.stream,streams,
                   (uint32_t)(sizeof(streams)/sizeof(streams[0])))||
               op->attention.prep.bits!=options->kv_bits||
               op->attention.attention.bits!=options->kv_bits||
               !cache_geometry(state_layer,options->kv_bits,cache_capacity)) {
                s=fail(e,LIE_INVALID,"Qwen4Exp QSA layer or KV/index cache is incompatible");goto done;
            }
            staged[i].attention=*op;
            lie_cuda_qwen4exp_attention_layer_args *q=&staged[i].attention;
            q->attention_readout.rows=status.rows;q->attention.rows=status.rows;
            q->attention_readout.mode=mode;q->attention.mode=mode;
            q->ffn.readout.mode=mode;q->ffn.moe.mode=mode;
            q->attention_writeback.rows=status.rows;q->ffn.readout.rows=status.rows;
            q->ffn.moe.rows=status.rows;q->ffn.grouped_writeback.rows=status.rows;
            q->ffn.grouped_writeback.expert_output_f32=mode==LIE_CUDA_QMM_DECODE;
            q->attention_writeback.mode=q->ffn.grouped_writeback.mode=mode;
            lie_cuda_qwen4exp_attention_args *a=&q->attention;
            a->prep.rows=status.rows;a->prep.capacity=cache_capacity;
            a->prep.context=context;a->prep.position=view.position;
            if(a->tile_rows>status.rows)a->tile_rows=status.rows;
            if(a->tile_rows) {
                if(a->tile_control.bytes!=2u*sizeof(uint32_t)||
                   !span_has(a->tile_control,sizeof(uint32_t))) {
                    s=fail(e,LIE_INVALID,
                        "Qwen4Exp tiled QSA control must cover two U32 words");
                    goto done;
                }
            }
            a->prep.k=state_layer->k;a->prep.v=state_layer->v;
            a->prep.index_keys=state_layer->index_keys;
            a->index.capacity=cache_capacity;a->index.context=context;
            a->index.position=view.position;a->index.keys=state_layer->index_keys;
            a->index.pooled=state_layer->pooled;
            a->selection.capacity=cache_capacity;a->selection.context=context;
            a->selection.position=view.position;
            a->attention.capacity=cache_capacity;a->attention.context=context;
            a->attention.position=view.position;a->attention.k=state_layer->k;
            a->attention.v=state_layer->v;
            if(a->tile_rows) {
                lie_cuda_span tile_position={a->tile_control.data,sizeof(uint32_t)};
                a->index.position=tile_position;
                a->selection.position=tile_position;
                a->attention.position=tile_position;
            }
            a->gate.rows=status.rows;
            if(options->kv_bits) {
                a->prep.k_scales=state_layer->k_scales;
                a->prep.v_scales=state_layer->v_scales;
                a->attention.k_scales=state_layer->k_scales;
                a->attention.v_scales=state_layer->v_scales;
            } else {
                a->prep.k_scales=(lie_cuda_span){0};
                a->prep.v_scales=(lie_cuda_span){0};
                a->attention.k_scales=(lie_cuda_span){0};
                a->attention.v_scales=(lie_cuda_span){0};
            }
            if(a->tile_rows) {
                a->index.rows=a->tile_rows;a->selection.rows=a->tile_rows;
                a->attention.rows=a->tile_rows;
            } else {
                a->index.rows=status.rows;a->selection.rows=status.rows;
                a->attention.rows=status.rows;
            }
        } else {s=fail(e,LIE_INVALID,"Unsupported Qwen4Exp state layer kind");goto done;}
    }
    if(ple->ple.abi_version!=LIE_CUDA_PLE_ABI||
       ple->ple.struct_bytes!=sizeof(ple->ple)||ple->ple.stream!=view.stream||
       !span_has(view.ple[0].tail[status.current],ple_tail_bytes)||
       !span_has(view.ple[0].tail[1u-status.current],ple_tail_bytes)) {
        s=fail(e,LIE_INVALID,"Qwen4Exp PLE state banks or active rows are incompatible");goto done;
    }
    staged_ple.ple.mode=mode;
    staged_ple.keep=status.rows;
    staged_ple.ple.rows=status.rows;
    staged_ple.ple.buffers[LIE_PLE_TAIL]=view.ple[0].tail[status.current];
    staged_ple.tail_candidate=view.ple[0].tail[1u-status.current];
    for(uint32_t i=0;i<layer_count;++i) {
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT)
            *layers[i].operation.recurrent=staged[i].recurrent;
        else *layers[i].operation.attention=staged[i].attention;
    }
    *ple=staged_ple;
    s=LIE_OK;
done:
    free(staged);return s;
}

lie_status lie_cuda_qwen4exp_ple_cohort_bind_states(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,const uint32_t *kept,
    const lie_cuda_span *statuses,uint32_t count,
    lie_cuda_qwen4exp_ple_cohort_args *cohort,lie_error *e) {
    if(!model||!states||!tickets||!kept||!statuses||!cohort||
       (uintptr_t)cohort%_Alignof(lie_cuda_qwen4exp_ple_cohort_args)||
       cohort->abi_version!=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI||
       cohort->struct_bytes!=sizeof(*cohort)||cohort->reserved||
       count==0u||count>LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SEGMENTS||
       cohort->segment_count!=count||!cohort->segments||
       (uintptr_t)cohort->segments%_Alignof(lie_cuda_qwen4exp_ple_cohort_segment)||
       cohort->layer.abi_version!=LIE_CUDA_QWEN4EXP_PLE_ABI||
       cohort->layer.struct_bytes!=sizeof(cohort->layer)||
       cohort->layer.ple.abi_version!=LIE_CUDA_PLE_ABI||
       cohort->layer.ple.struct_bytes!=sizeof(cohort->layer.ple)||
       !cohort->layer.ple.rows||!cohort->layer.ple.stream)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE cohort state binding arguments");

    lie_qwen_mlx_config expected;
    lie_status s=lie_qwen4exp_state_config(model,&expected,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||expected.ple_count!=1u||expected.layers!=LIE_QWEN4EXP_Q2_LAYERS||
       profile->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       profile->context_length==0u)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort has no validated AR state profile");
    if(expected.ple_kernel<2u||!expected.ngram_size||!expected.hc_streams||!expected.hidden)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort state profile has invalid tail geometry");
    uint64_t tail_bytes=expected.ple_kernel-1u;
    if(!mul_u64(tail_bytes,expected.ngram_size,&tail_bytes)||
       !mul_u64(tail_bytes,expected.hc_streams,&tail_bytes)||
       !mul_u64(tail_bytes,expected.hidden,&tail_bytes)||
       !mul_u64(tail_bytes,sizeof(uint16_t),&tail_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE cohort tail extent overflows");

    lie_cuda_qwen4exp_ple_cohort_segment staged[LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SEGMENTS];
    uint32_t rows=0;void *stream=cohort->layer.ple.stream;
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation||
           !statuses[i].data||statuses[i].bytes<sizeof(uint32_t)||
           (uintptr_t)statuses[i].data%_Alignof(uint32_t))
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE cohort slot ticket or status loan");
        for(uint32_t j=0;j<i;++j)if(states[j]==states[i])
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort repeats a request state slot");
        const lie_qwen_mlx_config *state_config=NULL;
        const lie_cuda_qwen_state_options *options=NULL;
        s=lie_cuda_qwen_state_configuration(states[i],&state_config,&options,e);
        if(s!=LIE_OK)return s;
        if(!state_config||!same_state_config(state_config,&expected)||!options||
           options->capacity>profile->context_length||!options->max_rows||
           options->rope_axes)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort slot uses an incompatible state profile");
        lie_cuda_qwen_state_status state;
        s=lie_cuda_qwen_state_snapshot(states[i],&state,e);if(s!=LIE_OK)return s;
        if(state.phase!=LIE_QWEN_STATE_ACTIVE||state.generation!=tickets[i].generation||
           !state.rows||state.rows>options->max_rows||kept[i]>state.rows||
           state.current>1u||state.position>profile->context_length||
           state.rows>profile->context_length-state.position||
           state.rows>UINT32_MAX-rows)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort slot is not a valid active window");
        lie_cuda_qwen_state_view view;
        s=lie_cuda_qwen_state_borrow(states[i],&view,e);if(s!=LIE_OK)return s;
        if(view.stream!=stream||view.current!=state.current||view.rows!=state.rows||
           !view.ple||!span_has(view.ple[0].tail[state.current],tail_bytes)||
           !span_has(view.ple[0].tail[1u-state.current],tail_bytes))
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort state tail does not match the shared graph");
        staged[i]=(lie_cuda_qwen4exp_ple_cohort_segment){
            .row_offset=rows,.rows=state.rows,.keep=kept[i],
            .tail=view.ple[0].tail[state.current],
            .candidate=view.ple[0].tail[1u-state.current],.status=statuses[i]};
        rows+=state.rows;
    }
    if(!rows||rows>cohort->layer.ple.rows)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE cohort exceeds the shared graph row extent");
    lie_cuda_qwen4exp_ple_cohort_args next=*cohort;
    next.segments=staged;next.layer.ple.rows=rows;next.layer.keep=rows;
    next.layer.ple.buffers[LIE_PLE_TAIL]=staged[0].tail;
    next.layer.ple.buffers[LIE_PLE_STATUS]=staged[0].status;
    next.layer.tail_candidate=staged[0].candidate;
    lie_cuda_qwen4exp_ple_sizes sizes;
    s=lie_cuda_qwen4exp_ple_cohort_validate(&next,&sizes,e);if(s!=LIE_OK)return s;
    memcpy((void *)cohort->segments,staged,(size_t)count*sizeof(*staged));
    next.segments=cohort->segments;*cohort=next;return LIE_OK;
}

static int same_loan(lie_row_pointer_loan loan,lie_cuda_span span) {
    return loan.address==(uint64_t)(uintptr_t)span.data&&loan.bytes==span.bytes;
}
static int valid_host(const void *p,uint64_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at&&at%alignment==0u&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-at;
}

lie_status lie_cuda_qwen4exp_qsa_cohort_bind_states(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    uint32_t mode,lie_error *e) {
    if(!model||!states||!tickets||!layers||!count||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||
       !valid_host(states,(uint64_t)count*sizeof(*states),_Alignof(lie_cuda_qwen_state *))||
       !valid_host(tickets,(uint64_t)count*sizeof(*tickets),_Alignof(lie_cuda_qwen_state_ticket))||
       !valid_host(layers,(uint64_t)layer_count*sizeof(*layers),_Alignof(lie_cuda_qwen4exp_decoder_layer))||
       layer_count!=LIE_QWEN4EXP_Q2_LAYERS||mode!=LIE_CUDA_QMM_DECODE)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort state binding arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    lie_qwen_mlx_config expected;
    lie_status status=lie_qwen4exp_state_config(model,&expected,e);
    if(status!=LIE_OK)return status;
    if(!profile||profile->trunk_layers!=layer_count||expected.layers!=layer_count||
       expected.ple_count!=1u||!profile->context_length)
        return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort has no validated AR model profile");

    lie_cuda_qwen_state_view views[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_cuda_qwen_state_status snapshots[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t capacities[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t kv_bits[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t total_rows=0,max_capacity=0;void *stream=NULL;
    for(uint32_t slot=0;slot<count;++slot) {
        if(!states[slot]||tickets[slot].owner!=states[slot]||!tickets[slot].generation)
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort State ticket");
        for(uint32_t prior=0;prior<slot;++prior)if(states[prior]==states[slot])
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort repeats a request State");
        const lie_qwen_mlx_config *state_config=NULL;
        const lie_cuda_qwen_state_options *options=NULL;
        status=lie_cuda_qwen_state_configuration(states[slot],&state_config,&options,e);
        if(status!=LIE_OK)return status;
        if(!state_config||!same_state_config(state_config,&expected)||!options||
           options->capacity>profile->context_length||!options->max_rows||options->rope_axes)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort slot uses an incompatible State profile");
        status=lie_cuda_qwen_state_snapshot(states[slot],&snapshots[slot],e);
        if(status!=LIE_OK)return status;
        lie_cuda_qwen_state_status *state=&snapshots[slot];
        if(state->phase!=LIE_QWEN_STATE_ACTIVE||state->generation!=tickets[slot].generation||
           !state->rows||state->rows>options->max_rows||state->current>1u||
           state->position>profile->context_length||
           state->rows>profile->context_length-state->position||
           state->rows>UINT32_MAX-total_rows)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort slot is not a valid active window");
        status=lie_cuda_qwen_state_borrow(states[slot],&views[slot],e);
        if(status!=LIE_OK)return status;
        if(!views[slot].stream||views[slot].current!=state->current||
           views[slot].rows!=state->rows||!views[slot].layers||
           !span_has(views[slot].position,sizeof(uint32_t)))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort State view is incomplete");
        if(slot==0u)stream=views[slot].stream;
        else if(stream!=views[slot].stream)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort States use different CUDA queues");
        status=lie_cuda_qwen_state_cache_capacity(states[slot],&capacities[slot],e);
        if(status!=LIE_OK)return status;
        kv_bits[slot]=options->kv_bits;
        if(capacities[slot]<state->position+state->rows||
           capacities[slot]>profile->context_length)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort slot cache does not cover its window");
        if(capacities[slot]>max_capacity)max_capacity=capacities[slot];
        total_rows+=state->rows;
    }
    if(total_rows>65535u)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort exceeds original signed row-table limits");

    uint32_t ordinal=0,recurrent_ordinal=0;
    lie_cuda_gdn_cycle *cycle_owner=NULL;lie_pending_rows_ticket cycle_ticket={0};
    for(uint32_t index=0;index<layer_count;++index) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,index);
        if(!fact||layers[index].abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
           layers[index].struct_bytes!=sizeof(layers[index])||
           layers[index].kind!=fact->kind)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort graph differs from the model layer order");
        if(fact->kind==LIE_QWEN4EXP_RECURRENT) {
            lie_cuda_qwen4exp_recurrent_layer_args *op=layers[index].operation.recurrent;
            const void *streams[]={op?op->attention_readout.stream:NULL,
                op?op->recurrent.stream:NULL,op?op->recurrent.gdn.stream:NULL,
                op?op->attention_writeback.stream:NULL,op?op->ffn.readout.stream:NULL,
                op?op->ffn.moe.stream:NULL,op?op->ffn.grouped_writeback.stream:NULL};
            if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
               op->struct_bytes!=sizeof(*op)||!op->multi_cycle||
               !streams_match(stream,streams,(uint32_t)(sizeof(streams)/sizeof(streams[0])))||
               op->recurrent.rows<total_rows||op->recurrent.gdn.rows<total_rows||
               op->attention_readout.rows<total_rows||
               op->ffn.readout.rows<total_rows||op->ffn.moe.rows<total_rows||
               op->attention_writeback.rows<total_rows||
               op->ffn.grouped_writeback.rows<total_rows)
                return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp recurrent layer lacks cohort-sized scratch or GDN cycle binding");
            const lie_cuda_qwen4exp_gdn_multi_binding *mb=op->multi_cycle;
            if(mb->abi_version!=LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI||
               mb->struct_bytes!=sizeof(*mb)||mb->reserved||!mb->owner||
               mb->cycle_layer!=recurrent_ordinal||!mb->ticket.generation||
               (recurrent_ordinal&&
                (mb->owner!=cycle_owner||mb->ticket.owner!=cycle_ticket.owner||
                 mb->ticket.generation!=cycle_ticket.generation)))
                return fail(e,LIE_INVALID,"Qwen4Exp GDN cohort binding does not match recurrent layer order");
            if(!recurrent_ordinal){cycle_owner=mb->owner;cycle_ticket=mb->ticket;}
            ++recurrent_ordinal;
            continue;
        }
        if(fact->kind!=LIE_QWEN4EXP_QSA_ATTENTION)
            return fail(e,LIE_INVALID,"Unsupported Qwen4Exp cohort layer kind");
        lie_cuda_qwen4exp_attention_layer_args *op=layers[index].operation.attention;
        const void *streams[]={op?op->attention_readout.stream:NULL,
            op?op->attention.stream:NULL,op?op->attention.prep.stream:NULL,
            op?op->attention.index.stream:NULL,op?op->attention.selection.stream:NULL,
            op?op->attention.attention.stream:NULL,op?op->attention.gate.stream:NULL,
            op?op->attention_writeback.stream:NULL,op?op->ffn.readout.stream:NULL,
            op?op->ffn.moe.stream:NULL,op?op->ffn.grouped_writeback.stream:NULL};
        if(!op||op->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
           op->struct_bytes!=sizeof(*op)||!op->multi_storage||
           !streams_match(stream,streams,(uint32_t)(sizeof(streams)/sizeof(streams[0])))||
           op->attention.tile_rows||op->attention.tile_control.data||op->attention.tile_control.bytes||
           op->attention.rows<total_rows||op->attention_readout.rows<total_rows||
           op->attention.prep.rows<total_rows||op->attention.index.rows<total_rows||
           op->attention.selection.rows<total_rows||op->attention.attention.rows<total_rows||
           op->attention.gate.rows<total_rows||
           op->ffn.readout.rows<total_rows||op->ffn.moe.rows<total_rows||
           op->attention_writeback.rows<total_rows||
           op->ffn.grouped_writeback.rows<total_rows)
            return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA layer lacks cohort storage or scratch");
        const lie_cuda_attn_multi_storage_binding *storage=op->multi_storage;
        const lie_cuda_attn_multi_binding *binding=storage->binding;
        if(storage->abi_version!=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI||
           storage->struct_bytes!=sizeof(*storage)||!binding||
           binding->abi_version!=LIE_CUDA_ATTN_MULTI_BINDING_ABI||
           binding->struct_bytes!=sizeof(*binding)||binding->layer!=ordinal||
           binding->tables.abi_version!=LIE_ROW_TABLES_ABI||
           binding->tables.struct_bytes!=sizeof(binding->tables)||
           binding->tables.streams!=count||binding->tables.layers!=profile->full_attention_layers||
           binding->tables.pointer_fields!=6u||binding->tables.auxiliary_fields||
           binding->tables.pointer_alignment<16u||
           binding->tables.segments.bytes<(uint64_t)count*sizeof(lie_row_tables_segment)||
           !valid_host(binding->tables.segments.data,
               (uint64_t)count*sizeof(lie_row_tables_segment),
               _Alignof(lie_row_tables_segment))||
           binding->positions.bytes<(uint64_t)count*sizeof(lie_cuda_span)||
           !valid_host(binding->positions.data,(uint64_t)count*sizeof(lie_cuda_span),
               _Alignof(lie_cuda_span))||
           !valid_host(storage->capacities.data,(uint64_t)count*sizeof(uint32_t),_Alignof(uint32_t))||
           storage->capacities.bytes!=(uint64_t)count*sizeof(uint32_t))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort table metadata does not match its model ordinal or slots");
        const lie_row_tables_segment *segments=binding->tables.segments.data;
        const lie_cuda_span *positions=binding->positions.data;
        const uint32_t *actual_capacities=storage->capacities.data;
        const uint32_t layer_bits=op->attention.prep.bits;
        const uint64_t pointer_bytes=(uint64_t)profile->full_attention_layers*
            6u*sizeof(lie_row_pointer_loan);
        for(uint32_t slot=0;slot<count;++slot) {
            const lie_cuda_qwen_state_status *state=&snapshots[slot];
            const lie_cuda_qwen_layer_state *sl=&views[slot].layers[index];
            if(kv_bits[slot]!=layer_bits||segments[slot].first!=state->position||segments[slot].rows!=state->rows||
               positions[slot].data!=views[slot].position.data||
               positions[slot].bytes!=views[slot].position.bytes||
               actual_capacities[slot]!=capacities[slot]||
               segments[slot].pointers.bytes<pointer_bytes||
               !valid_host(segments[slot].pointers.data,pointer_bytes,
                   _Alignof(lie_row_pointer_loan)))
                return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort segment differs from an active State window");
            const lie_row_pointer_loan *loans=(const lie_row_pointer_loan *)
                ((const unsigned char *)segments[slot].pointers.data+
                 (uint64_t)ordinal*6u*sizeof(lie_row_pointer_loan));
            if(!same_loan(loans[0],sl->k)||!same_loan(loans[1],sl->v)||
               (layer_bits&&(!same_loan(loans[2],sl->k_scales)||
                          !same_loan(loans[3],sl->v_scales)))||
               (!layer_bits&&(loans[2].address||loans[2].bytes||
                            loans[3].address||loans[3].bytes))||
               !same_loan(loans[4],sl->index_keys)||!same_loan(loans[5],sl->pooled))
                return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort pointer table does not name the slot's original cache loans");
        }
        ++ordinal;
    }
    if(ordinal!=profile->full_attention_layers||recurrent_ordinal!=profile->recurrent_layers)
        return fail(e,LIE_INVALID,"Qwen4Exp cohort QSA layer count differs from model metadata");

    /* Preflight has succeeded for every slot/layer. The remaining updates
     * specialize descriptors and cannot fail. */
    for(uint32_t index=0;index<layer_count;++index) {
        if(layers[index].kind==LIE_QWEN4EXP_RECURRENT) {
            lie_cuda_qwen4exp_recurrent_layer_args *op=layers[index].operation.recurrent;
            op->recurrent.rows=op->recurrent.gdn.rows=total_rows;
            op->recurrent.gdn.mode=LIE_CUDA_QMM_DECODE;
            op->attention_readout.rows=op->attention_writeback.rows=total_rows;
            op->ffn.readout.rows=op->ffn.moe.rows=op->ffn.grouped_writeback.rows=total_rows;
            op->attention_readout.mode=op->ffn.readout.mode=op->ffn.moe.mode=LIE_CUDA_QMM_DECODE;
            op->ffn.grouped_writeback.expert_output_f32=1u;
            op->attention_writeback.mode=op->ffn.grouped_writeback.mode=LIE_CUDA_QMM_DECODE;
        } else {
            lie_cuda_qwen4exp_attention_layer_args *op=layers[index].operation.attention;
            op->attention.rows=op->attention.prep.rows=op->attention.index.rows=
                op->attention.selection.rows=op->attention.attention.rows=total_rows;
            op->attention.gate.rows=total_rows;op->attention.mode=LIE_CUDA_QMM_DECODE;
            op->attention.prep.capacity=op->attention.index.capacity=
                op->attention.selection.capacity=op->attention.attention.capacity=max_capacity;
            op->attention.prep.context=op->attention.index.context=
                op->attention.selection.context=op->attention.attention.context=max_capacity;
            /* The shared arena also serves sparse windows. The short
             * collective borrows only the dense attention workspace. */
            if(!lie_cuda_attn_multi_uses_score_storage(max_capacity))
                op->attention.index.scores=op->attention.selection.scores=(lie_cuda_span){0};
            /* Canonical primitive descriptors name stream zero's actual
             * cache loans; per-stream kernels obtain peers from the tables. */
            const lie_cuda_qwen_layer_state *first=&views[0].layers[index];
            op->attention.prep.k=op->attention.attention.k=first->k;
            op->attention.prep.v=op->attention.attention.v=first->v;
            op->attention.prep.index_keys=op->attention.index.keys=first->index_keys;
            op->attention.index.pooled=first->pooled;
            op->attention.prep.k_scales=op->attention.attention.k_scales=
                kv_bits[0]?first->k_scales:(lie_cuda_span){0};
            op->attention.prep.v_scales=op->attention.attention.v_scales=
                kv_bits[0]?first->v_scales:(lie_cuda_span){0};
            op->attention.prep.position=views[0].position;
            op->attention.index.position=views[0].position;
            op->attention.selection.position=views[0].position;
            op->attention.attention.position=views[0].position;
            op->attention_readout.rows=op->attention_writeback.rows=total_rows;
            op->ffn.readout.rows=op->ffn.moe.rows=op->ffn.grouped_writeback.rows=total_rows;
            op->attention_readout.mode=op->ffn.readout.mode=op->ffn.moe.mode=LIE_CUDA_QMM_DECODE;
            op->ffn.grouped_writeback.expert_output_f32=1u;
            op->attention_writeback.mode=op->ffn.grouped_writeback.mode=LIE_CUDA_QMM_DECODE;
        }
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_compute_bind_cohort(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_cohort_args *ple_cohort,lie_cuda_span joined_ids,
    lie_cuda_span joined_ple_words_host,uint32_t mode,lie_error *e) {
    if(!compute||!states||!tickets||!layers||!ple_cohort||
       !count||count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||
       layer_count!=LIE_QWEN4EXP_Q2_LAYERS||mode!=LIE_CUDA_QMM_DECODE||
       (uintptr_t)compute%_Alignof(lie_cuda_qwen4exp_compute_args)||
       compute->abi_version!=LIE_CUDA_QWEN4EXP_COMPUTE_ABI||
       compute->struct_bytes!=sizeof(*compute)||!compute->model||!compute->weights||
       !valid_host(states,(uint64_t)count*sizeof(*states),_Alignof(lie_cuda_qwen_state *))||
       !valid_host(tickets,(uint64_t)count*sizeof(*tickets),_Alignof(lie_cuda_qwen_state_ticket))||
       !valid_host(layers,(uint64_t)layer_count*sizeof(*layers),_Alignof(lie_cuda_qwen4exp_decoder_layer))||
       (uintptr_t)ple_cohort%_Alignof(lie_cuda_qwen4exp_ple_cohort_args)||
       ple_cohort->abi_version!=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI||
       ple_cohort->struct_bytes!=sizeof(*ple_cohort)||ple_cohort->reserved||
       ple_cohort->segment_count!=count||
       !ple_cohort->segments||
       !valid_host(ple_cohort->segments,(uint64_t)count*sizeof(*ple_cohort->segments),
           _Alignof(lie_cuda_qwen4exp_ple_cohort_segment)))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined compute binding arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(compute->model);
    if(!profile)return fail(e,LIE_INVALID,"Qwen4Exp joined compute has no model profile");

    uint32_t total_rows=0;void *stream=NULL;
    lie_cuda_qwen4exp_ple_cohort_segment segments[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t kept[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_cuda_span ple_status[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    memcpy(segments,ple_cohort->segments,(size_t)count*sizeof(*segments));
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation||
           !segments[i].status.data||segments[i].status.bytes<sizeof(uint32_t))
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp joined State or PLE status loan");
        lie_cuda_qwen_state_status state;
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&state,e);if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_view view;
        s=lie_cuda_qwen_state_borrow(states[i],&view,e);if(s!=LIE_OK)return s;
        if(state.phase!=LIE_QWEN_STATE_ACTIVE||state.generation!=tickets[i].generation||
           !state.rows||state.rows>UINT32_MAX-total_rows||!view.stream||
           view.rows!=state.rows||view.current!=state.current)
            return fail(e,LIE_INVALID,"Qwen4Exp joined State ticket is stale or inconsistent");
        if(i==0u)stream=view.stream;
        else if(view.stream!=stream)
            return fail(e,LIE_INVALID,"Qwen4Exp joined States do not share the graph CUDA queue");
        total_rows+=state.rows;kept[i]=segments[i].keep;ple_status[i]=segments[i].status;
    }
    if(total_rows>65535u)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp joined forward exceeds original row-table limits");
    uint64_t id_bytes,ple_bytes;
    if(!mul_u64(total_rows,sizeof(int32_t),&id_bytes)||
       !mul_u64(total_rows,profile->ple_heads,&ple_bytes)||
       !mul_u64(ple_bytes,profile->ple_dimension,&ple_bytes)||
       !mul_u64(ple_bytes,sizeof(uint16_t),&ple_bytes)||
       !span_has(joined_ids,id_bytes)||
       (uintptr_t)joined_ids.data%_Alignof(int32_t)||
       !span_has(joined_ple_words_host,ple_bytes)||
       (uintptr_t)joined_ple_words_host.data%_Alignof(uint16_t))
        return fail(e,LIE_INVALID,"Joined Qwen4Exp IDs or PLE rows do not cover the full cohort");

    staged_layer staged_ops[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_decoder_layer staged_layers[LIE_QWEN4EXP_Q2_LAYERS];
    for(uint32_t i=0;i<layer_count;++i) {
        staged_layers[i]=layers[i];
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            if(!layers[i].operation.recurrent)
                return fail(e,LIE_INVALID,"Qwen4Exp joined recurrent descriptor is missing");
            staged_ops[i].recurrent=*layers[i].operation.recurrent;
            staged_layers[i].operation.recurrent=&staged_ops[i].recurrent;
        } else if(layers[i].kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            if(!layers[i].operation.attention)
                return fail(e,LIE_INVALID,"Qwen4Exp joined QSA descriptor is missing");
            staged_ops[i].attention=*layers[i].operation.attention;
            staged_layers[i].operation.attention=&staged_ops[i].attention;
        } else return fail(e,LIE_INVALID,"Unsupported Qwen4Exp joined decoder layer");
    }
    lie_cuda_qwen4exp_ple_cohort_segment bound_segments[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    memcpy(bound_segments,segments,(size_t)count*sizeof(*segments));
    lie_cuda_qwen4exp_ple_cohort_args staged_ple=*ple_cohort;
    staged_ple.segments=bound_segments;
    /* Multiple independent decode rows are not a serial prefill window. */
    staged_ple.layer.ple.mode=mode;
    lie_status s=lie_cuda_qwen4exp_qsa_cohort_bind_states(compute->model,
        states,tickets,count,staged_layers,layer_count,mode,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_ple_cohort_bind_states(compute->model,states,tickets,
        kept,ple_status,count,&staged_ple,e);
    if(s!=LIE_OK)return s;

    lie_cuda_qwen4exp_compute_args staged_compute=*compute;
    if(staged_compute.embedding.abi_version!=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI||
       staged_compute.embedding.struct_bytes!=sizeof(staged_compute.embedding)||
       staged_compute.head.abi_version!=LIE_CUDA_QWEN4EXP_HEAD_ABI||
       staged_compute.head.struct_bytes!=sizeof(staged_compute.head)||
       staged_compute.head.mixer.abi_version!=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI||
       staged_compute.head.mixer.struct_bytes!=sizeof(staged_compute.head.mixer)||
       staged_compute.head.mixer.rows<total_rows)
        return fail(e,LIE_INVALID,"Qwen4Exp joined embedding or vocabulary head is not cohort-sized");
    const lie_qwen4exp_layer *first_profile=lie_qwen4exp_gguf_layer(compute->model,0);
    const lie_cuda_qwen4exp_hc_readout_args *first=first_profile?
        readout_for_layer(&staged_layers[0],first_profile->kind):NULL;
    const lie_cuda_qwen4exp_hc_readout_args *last_profile_readout=NULL;
    const lie_qwen4exp_layer *last_profile=lie_qwen4exp_gguf_layer(compute->model,layer_count-1u);
    lie_cuda_qwen4exp_hc_readout_args *last_ffn=last_profile?
        ffn_readout_for_layer(&staged_layers[layer_count-1u],last_profile->kind):NULL;
    if(!first||!last_ffn||first->stream!=stream||
       !last_profile||!last_ffn->stream||last_ffn->stream!=stream)
        return fail(e,LIE_INVALID,"Qwen4Exp joined forward lacks shared H/PSS or final head scratch");
    last_profile_readout=first;
    uint64_t h_row,pss_row,h_bytes,pss_bytes;
    if(!mul_u64(profile->hidden,profile->hc_streams,&h_row)||
       !mul_u64(h_row,sizeof(uint16_t),&h_row)||
       !mul_u64(profile->hc_low_rank/32u,profile->hc_streams,&pss_row)||
       !mul_u64(pss_row,sizeof(float),&pss_row)||
       !mul_u64(h_row,total_rows,&h_bytes)||
       !mul_u64(pss_row,total_rows,&pss_bytes)||
       !span_has(last_profile_readout->h,h_bytes)||
       !span_has(last_profile_readout->pss,pss_bytes))
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp joined H/PSS buffers do not cover all request rows");

    lie_cuda_qwen4exp_embedding_args *embedding=&staged_compute.embedding;
    embedding->ids=joined_ids;embedding->rows=total_rows;
    embedding->vocabulary=profile->vocabulary;embedding->hidden=profile->hidden;
    embedding->copies=profile->hc_streams;embedding->stream=stream;
    lie_cuda_qwen4exp_decoder_args *decoder=&staged_compute.decoder;
    if(decoder->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       decoder->struct_bytes!=sizeof(*decoder))
        return fail(e,LIE_INVALID,"Qwen4Exp joined decoder ABI is invalid");
    decoder->model=compute->model;decoder->rows=total_rows;decoder->mode=mode;
    decoder->layer_count=layer_count;decoder->layers=staged_layers;
    decoder->ple=&staged_ple.layer;decoder->ple_cohort=&staged_ple;
    lie_cuda_qwen4exp_head_args *head=&staged_compute.head;
    head->model=compute->model;head->weights=compute->weights;
    head->mixer.rows=total_rows;head->mixer.stream=stream;head->mixer.mode=mode;
    head->mixer.epsilon=(float)profile->rms_epsilon;
    head->mixer.h=last_profile_readout->h;head->mixer.h.bytes=h_bytes;
    head->mixer.pss=last_profile_readout->pss;head->mixer.pss.bytes=pss_bytes;
    head->mixer.normed=last_ffn->normed;head->mixer.down_logits=last_ffn->down_logits;
    head->mixer.activations=last_ffn->activations;head->mixer.mixed=last_ffn->mixed;
    staged_compute.ple_words_host=joined_ple_words_host;
    lie_cuda_qwen4exp_compute_sizes validated_sizes;
    s=lie_cuda_qwen4exp_compute_validate(&staged_compute,&validated_sizes,e);
    if(s!=LIE_OK)return s;

    /* Commit all staged descriptors together after the full forward preflight. */
    for(uint32_t i=0;i<layer_count;++i) {
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT)
            *layers[i].operation.recurrent=staged_ops[i].recurrent;
        else *layers[i].operation.attention=staged_ops[i].attention;
    }
    lie_cuda_qwen4exp_ple_cohort_segment *output_segments=(void *)ple_cohort->segments;
    memcpy(output_segments,bound_segments,(size_t)count*sizeof(*bound_segments));
    staged_ple.segments=output_segments;*ple_cohort=staged_ple;
    staged_compute.decoder.layers=layers;staged_compute.decoder.ple=&ple_cohort->layer;
    staged_compute.decoder.ple_cohort=ple_cohort;*compute=staged_compute;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_compute_bind_state_mode(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *ple,uint32_t mode,lie_error *e) {
    if(!compute||mode>LIE_CUDA_QMM_PREFILL||compute->abi_version!=LIE_CUDA_QWEN4EXP_COMPUTE_ABI||
       compute->struct_bytes!=sizeof(*compute)||!compute->model||!compute->weights||
       !state||!layers||!ple||layer_count!=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp forward state binding arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(compute->model);
    if(!profile)return fail(e,LIE_INVALID,"Qwen4Exp state binding has no model profile");
    lie_cuda_qwen4exp_compute_args staged=*compute;
    lie_cuda_qwen4exp_embedding_args *embedding=&staged.embedding;
    lie_cuda_qwen4exp_decoder_args *decoder=&staged.decoder;
    lie_cuda_qwen4exp_head_args *head=&staged.head;
    if(embedding->abi_version!=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI||
       embedding->struct_bytes!=sizeof(*embedding)||!empty_tensor(&embedding->table)||
       (embedding->vocabulary&&embedding->vocabulary!=profile->vocabulary)||
       (embedding->hidden&&embedding->hidden!=profile->hidden)||
       (embedding->copies&&embedding->copies!=profile->hc_streams))
        return fail(e,LIE_INVALID,"Qwen4Exp embedding descriptor cannot bind this state window");
    if(decoder->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       decoder->struct_bytes!=sizeof(*decoder)||
       decoder->ple_cohort||
       (decoder->model&&decoder->model!=compute->model)||
       (decoder->layers&&decoder->layers!=layers)||
       (decoder->ple&&decoder->ple!=ple)||
       (decoder->layer_count&&decoder->layer_count!=layer_count))
        return fail(e,LIE_INVALID,"Qwen4Exp decoder descriptor references another graph");
    if(head->abi_version!=LIE_CUDA_QWEN4EXP_HEAD_ABI||
       head->struct_bytes!=sizeof(*head)||head->output_f32>1u||
       (head->model&&head->model!=compute->model)||
       (head->weights&&head->weights!=compute->weights)||
       head->mixer.abi_version!=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI||
       head->mixer.struct_bytes!=sizeof(head->mixer)||head->mixer.has_inject||
       !empty_tensor(&head->mixer.inject_weight)||
       !empty_span(head->mixer.inject_logits)||!empty_span(head->mixer.injection))
        return fail(e,LIE_INVALID,"Qwen4Exp final head descriptor is not the no-injection model head");
    const float epsilon=(float)profile->rms_epsilon;
    if(head->mixer.epsilon!=0.f&&head->mixer.epsilon!=epsilon)
        return fail(e,LIE_INVALID,"Qwen4Exp final head epsilon differs from model metadata");
    if(embedding->stream&&head->mixer.stream&&embedding->stream!=head->mixer.stream)
        return fail(e,LIE_INVALID,"Qwen4Exp embedding and final head use different queues");

    lie_cuda_qwen_state_status status;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    if(ticket.owner!=state||!ticket.generation||status.phase!=LIE_QWEN_STATE_ACTIVE||
       status.generation!=ticket.generation||!status.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp forward state ticket is not the active window");
    lie_cuda_qwen_state_view view;
    s=lie_cuda_qwen_state_borrow(state,&view,e);if(s!=LIE_OK)return s;
    if(!view.stream||view.rows!=status.rows||!span_has(view.ids,
       (uint64_t)status.rows*sizeof(int32_t)))
        return fail(e,LIE_INVALID,"Qwen4Exp forward state has no active IDs or queue");

    const uint32_t selected=head->mixer.rows?head->mixer.rows:1u;
    if((selected!=1u&&selected!=status.rows)||!profile->hc_streams||
       !profile->hc_low_rank||profile->hc_low_rank%32u)
        return fail(e,LIE_INVALID,"Qwen4Exp final head row selection is invalid");
    uint64_t h_row,pss_row,h_total,pss_total,h_offset,pss_offset;
    if(!mul_u64(profile->hidden,profile->hc_streams,&h_row)||
       !mul_u64(h_row,2u,&h_row)||
       !mul_u64(profile->hc_low_rank/32u,profile->hc_streams,&pss_row)||
       !mul_u64(pss_row,sizeof(float),&pss_row)||
       !mul_u64(h_row,status.rows,&h_total)||
       !mul_u64(pss_row,status.rows,&pss_total))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp active H/PSS extent overflows");
    const lie_qwen4exp_layer *first_profile=lie_qwen4exp_gguf_layer(compute->model,0);
    const lie_cuda_qwen4exp_hc_readout_args *first=first_profile?
        readout_for_layer(&layers[0],first_profile->kind):NULL;
    if(!first||first->abi_version!=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI||
       first->struct_bytes!=sizeof(*first)||
       !span_has(first->h,h_total)||!span_has(first->pss,pss_total)||
       embedding->output.data!=first->h.data||!span_has(embedding->output,h_total)||
       ple->ple.abi_version!=LIE_CUDA_PLE_ABI||
       ple->ple.struct_bytes!=sizeof(ple->ple)||
       ple->ple.buffers[LIE_PLE_H].data!=first->h.data||
       ple->ple.buffers[LIE_PLE_OUT].data!=first->h.data)
        return fail(e,LIE_INVALID,"Qwen4Exp active forward does not share the full H/PSS state spans");
    for(uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(compute->model,i);
        const lie_cuda_qwen4exp_hc_readout_args *r=fact?
            readout_for_layer(&layers[i],fact->kind):NULL;
        if(!r||r->abi_version!=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI||
           r->struct_bytes!=sizeof(*r)||r->h.data!=first->h.data||
           r->pss.data!=first->pss.data||
           !span_has(r->h,h_total)||!span_has(r->pss,pss_total))
            return fail(e,LIE_INVALID,"Qwen4Exp layer graph does not share the active H/PSS buffers");
    }
    if(!mul_u64(status.rows-selected,h_row,&h_offset)||
       !mul_u64(status.rows-selected,pss_row,&pss_offset)||
       !slice(first->h,h_offset,h_row*selected,&head->mixer.h)||
       !slice(first->pss,pss_offset,pss_row*selected,&head->mixer.pss))
        return fail(e,LIE_INVALID,"Qwen4Exp final head row slice exceeds active H/PSS storage");
    const lie_qwen4exp_layer *last_profile=
        lie_qwen4exp_gguf_layer(compute->model,layer_count-1u);
    lie_cuda_qwen4exp_hc_readout_args *last_ffn=last_profile?
        ffn_readout_for_layer(&layers[layer_count-1u],last_profile->kind):NULL;
    if(!last_ffn)
        return fail(e,LIE_INVALID,"Qwen4Exp final decoder FFN cannot lend head scratch");

    /* All remaining assignments are infallible. The decoder binder itself
     * stages every layer and PLE descriptor and commits only after validation. */
    s=lie_cuda_qwen4exp_decoder_bind_state_mode(compute->model,state,ticket,layers,
        layer_count,ple,mode,e);if(s!=LIE_OK)return s;
    /* The ordered final head runs after the last decoder FFN; reuse its
     * scratch loans, whose workspace lifetime extends through head execution. */
    head->mixer.normed=last_ffn->normed;
    head->mixer.down_logits=last_ffn->down_logits;
    head->mixer.activations=last_ffn->activations;
    head->mixer.mixed=last_ffn->mixed;
    embedding->rows=status.rows;embedding->vocabulary=profile->vocabulary;
    embedding->hidden=profile->hidden;embedding->copies=profile->hc_streams;
    embedding->stream=view.stream;embedding->ids=view.ids;
    decoder->model=compute->model;decoder->rows=status.rows;decoder->mode=mode;
    decoder->layer_count=layer_count;decoder->layers=layers;decoder->ple=ple;
    head->model=compute->model;head->weights=compute->weights;
    head->mixer.rows=selected;head->mixer.stream=view.stream;head->mixer.mode=mode;
    head->mixer.epsilon=epsilon;
    *compute=staged;return LIE_OK;
}

static lie_status seal_cancelled_window(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_status original,lie_error *e) {
    lie_error original_error={0},seal_error={0};
    if(e)original_error=*e;
    lie_status s=lie_cuda_qwen_state_seal(state,ticket,(lie_cuda_span){0},&seal_error);
    if(s!=LIE_OK) {
        if(e)*e=seal_error;
        return s;
    }
    if(e)*e=original_error;
    return original;
}

lie_status lie_cuda_qwen4exp_compute_submit(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *ple,lie_error *e) {
    if(!state||ticket.owner!=state||!ticket.generation)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp active state ticket for submit");
    if(!compute) {
        lie_status s=fail(e,LIE_INVALID,"Missing Qwen4Exp forward descriptor");
        return seal_cancelled_window(state,ticket,s,e);
    }
    lie_status s=lie_cuda_qwen4exp_compute_bind_state(compute,state,ticket,
        layers,layer_count,ple,e);
    if(s!=LIE_OK)return seal_cancelled_window(state,ticket,s,e);
    s=lie_cuda_qwen4exp_compute_enqueue(compute,e);
    if(s!=LIE_OK)return seal_cancelled_window(state,ticket,s,e);
    return lie_cuda_qwen_state_seal(state,ticket,compute->completion_status,e);
}

lie_status lie_cuda_qwen4exp_compute_poll(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,uint32_t *done,uint32_t *committed,
    lie_error *e) {
    if(!state||ticket.owner!=state||!ticket.generation||!done||!committed)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp completion poll arguments");
    *done=0;*committed=0;
    lie_cuda_qwen_state_status before;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&before,e);if(s!=LIE_OK)return s;
    if(before.generation!=ticket.generation)
        return fail(e,LIE_INVALID,"Qwen4Exp completion poll ticket is stale");

    uint32_t event_done=0;
    s=lie_cuda_qwen_state_poll(state,ticket,&event_done,e);if(s!=LIE_OK)return s;
    if(!event_done)return LIE_OK;
    lie_cuda_qwen_state_status current;
    s=lie_cuda_qwen_state_snapshot(state,&current,e);if(s!=LIE_OK)return s;
    if(before.phase==LIE_QWEN_STATE_COMMITTING) {
        if(current.phase!=LIE_QWEN_STATE_IDLE)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp accepted state commit ended in an invalid phase");
        *done=1;*committed=1;return LIE_OK;
    }
    if(current.phase!=LIE_QWEN_STATE_READY)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp forward completion did not become READY");
    if(current.cancelled||current.numerical_status) {
        const lie_status rejected=current.cancelled?LIE_CANCELLED:LIE_BACKEND_FAILED;
        s=lie_cuda_qwen_state_resolve(state,ticket,0,e);if(s!=LIE_OK)return s;
        *done=1;
        return fail(e,rejected,current.cancelled?
            "Qwen4Exp forward window was cancelled":
            "Qwen4Exp forward reported a numerical fault; state was discarded");
    }
    s=lie_cuda_qwen_state_resolve(state,ticket,1,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_state_snapshot(state,&current,e);if(s!=LIE_OK)return s;
    if(current.phase==LIE_QWEN_STATE_IDLE) {
        *done=1;*committed=1;return LIE_OK;
    }
    if(current.phase!=LIE_QWEN_STATE_COMMITTING)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp state resolve ended in an invalid phase");
    event_done=0;
    s=lie_cuda_qwen_state_poll(state,ticket,&event_done,e);if(s!=LIE_OK)return s;
    if(!event_done)return LIE_OK;
    s=lie_cuda_qwen_state_snapshot(state,&current,e);if(s!=LIE_OK)return s;
    if(current.phase!=LIE_QWEN_STATE_IDLE)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp asynchronous state commit did not retire");
    *done=1;*committed=1;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_decoder_bind_state(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *ple,lie_error *e) {
    if(!state)return fail(e,LIE_INVALID,"Missing Qwen4Exp state owner");
    lie_cuda_qwen_state_status status;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_decoder_bind_state_mode(model,state,ticket,layers,
        layer_count,ple,status.rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,e);
}
lie_status lie_cuda_qwen4exp_compute_bind_state(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_qwen4exp_decoder_layer *layers,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *ple,lie_error *e) {
    if(!state)return fail(e,LIE_INVALID,"Missing Qwen4Exp state owner");
    lie_cuda_qwen_state_status status;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_compute_bind_state_mode(compute,state,ticket,layers,
        layer_count,ple,status.rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,e);
}
