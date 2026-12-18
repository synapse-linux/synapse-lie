/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_state.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

enum { LAYERS=LIE_QWEN4EXP_Q2_LAYERS,RECURRENT=36,ROWS=7,CAPACITY=2048 };
struct lie_qwen4exp_gguf { uint32_t marker; };
struct lie_cuda_qwen_state {
    lie_cuda_qwen_state_status status;
    lie_cuda_qwen_state_view view;
    lie_qwen_mlx_config config;
    lie_cuda_qwen_state_options options;
    uint32_t cache_capacity;
};
struct lie_pending_rows { lie_pending_rows_options options; };
struct lie_cuda_gdn_cycle { uint32_t marker; };
static lie_qwen4exp_config model_config;
static lie_qwen4exp_layer model_layers[LAYERS];
static lie_qwen_mlx_config state_config;
static lie_cuda_qwen_layer_state state_layers[LAYERS];
static lie_cuda_qwen_ple_state state_ple[1];
static lie_cuda_qwen_state state;
static lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];
static lie_status mock_enqueue_status;
static uint32_t mock_enqueue_calls,mock_seal_calls;
static lie_cuda_span mock_sealed_status;
static uint32_t mock_event_pending_polls,mock_commit_pending_polls;
static uint32_t mock_async_commit,mock_accept_calls,mock_discard_calls;
static uint32_t mock_cohort_validate_calls;
static uint32_t mock_compute_validate_calls;
static lie_status mock_compute_validate_status=LIE_OK;
static uint32_t mock_qsa_upload_calls;
static lie_status mock_qsa_upload_status=LIE_OK;
static struct lie_pending_rows mock_pending_core;
static struct lie_cuda_gdn_cycle mock_gdn_cycle={1u};
static lie_status mock_pending_begin_status=LIE_OK,mock_gdn_begin_status=LIE_OK;
static uint32_t mock_pending_begin_calls,mock_gdn_begin_calls,mock_gdn_abort_calls;
static lie_pending_rows_input mock_pending_inputs[2];
static lie_pending_rows_ticket mock_pending_ticket;

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m?&model_config:NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,
    uint32_t i) { return m&&i<LAYERS?&model_layers[i]:NULL; }
lie_status lie_qwen4exp_state_config(const lie_qwen4exp_gguf *m,
    lie_qwen_mlx_config *out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;*out=state_config;return LIE_OK;
}
lie_status lie_qwen4exp_ngram_options(const lie_qwen4exp_gguf *m,
    lie_qwen_ngram_options *out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;
    *out=(lie_qwen_ngram_options){.abi_version=LIE_QWEN4EXP_NGRAM_OPTIONS_ABI,
        .struct_bytes=sizeof(*out),.order=3u,.heads_per_order=8u,.eos_token=2u};
    for(uint32_t i=0;i<LIE_QWEN4EXP_NGRAM_HEADS;++i) {
        out->vocab[i]=320000u;out->offsets[i]=0u;
    }
    for(uint32_t i=0;i<LIE_QWEN4EXP_NGRAM_ORDER;++i)
        out->multipliers[i]=UINT64_C(0x9e3779b97f4a7c15)*(i+1u);
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_cohort_validate(
    const lie_cuda_qwen4exp_ple_cohort_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    (void)e;if(!a||!out||a->segment_count!=2u||!a->segments||
       a->segments[0].row_offset!=0u||!a->segments[0].rows||
       a->segments[1].row_offset!=a->segments[0].rows||!a->segments[1].rows||
       a->layer.ple.rows!=a->segments[0].rows+a->segments[1].rows||
       a->layer.keep!=a->layer.ple.rows)return LIE_INVALID;
    ++mock_cohort_validate_calls;memset(out,0,sizeof(*out));return LIE_OK;
}
lie_status lie_cuda_qwen_state_configuration(lie_cuda_qwen_state *s,
    const lie_qwen_mlx_config **c,const lie_cuda_qwen_state_options **o,
    lie_error *e) {
    (void)e;if(!s||!c||!o)return LIE_INVALID;*c=&s->config;*o=&s->options;return LIE_OK;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_view *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->view;return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_capacity(lie_cuda_qwen_state *s,
    uint32_t *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->cache_capacity;return LIE_OK;
}
lie_status lie_pending_rows_configuration(lie_pending_rows *p,
    lie_pending_rows_options *out,lie_error *e) {
    (void)e;if(!p||!out)return LIE_INVALID;*out=p->options;return LIE_OK;
}
lie_status lie_pending_rows_begin(lie_pending_rows *p,
    const lie_pending_rows_input *inputs,uint32_t count,
    lie_pending_rows_ticket *out,lie_error *e) {
    (void)e;if(!p||!inputs||count!=2u||!out)return LIE_INVALID;
    ++mock_pending_begin_calls;
    if(mock_pending_begin_status!=LIE_OK)return mock_pending_begin_status;
    memcpy(mock_pending_inputs,inputs,count*sizeof(*inputs));
    *out=mock_pending_ticket;return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_begin(lie_cuda_gdn_cycle *p,
    lie_pending_rows_ticket ticket,lie_cuda_span states,lie_error *e) {
    (void)e;if(p!=&mock_gdn_cycle||ticket.owner!=mock_pending_ticket.owner||
       ticket.generation!=mock_pending_ticket.generation||states.bytes!=2u*sizeof(lie_cuda_gdn_pending_state)||!states.data)
        return LIE_INVALID;
    ++mock_gdn_begin_calls;
    const lie_cuda_gdn_pending_state *v=states.data;
    assert(v[0].id==3u&&v[1].id==9u);
    assert(v[0].convolution.bytes==RECURRENT*sizeof(lie_cuda_span));
    assert(v[1].recurrent.bytes==RECURRENT*sizeof(lie_cuda_span));
    return mock_gdn_begin_status;
}
lie_status lie_cuda_gdn_cycle_begin_paired(lie_cuda_gdn_cycle *p,
    lie_pending_rows_ticket ticket,lie_cuda_span states,lie_cuda_span convolution,
    lie_cuda_span recurrent,lie_error *e) {
    assert(convolution.bytes==2u*RECURRENT*sizeof(lie_cuda_span));
    assert(recurrent.bytes==convolution.bytes);
    const lie_cuda_gdn_pending_state *input=states.data;
    const lie_cuda_span *conv_out=convolution.data,*state_out=recurrent.data;
    for(uint32_t slot=0;slot<2u;++slot) {
        const lie_cuda_span *conv_in=input[slot].convolution.data;
        const lie_cuda_span *state_in=input[slot].recurrent.data;
        for(uint32_t layer=0;layer<RECURRENT;++layer) {
            assert(conv_out[layer*2u+slot].data!=conv_in[layer].data);
            assert(state_out[layer*2u+slot].data!=state_in[layer].data);
        }
    }
    return lie_cuda_gdn_cycle_begin(p,ticket,states,e);
}
lie_status lie_cuda_gdn_cycle_abort(lie_cuda_gdn_cycle *p,
    lie_pending_rows_ticket ticket,lie_error *e) {
    (void)e;if(p!=&mock_gdn_cycle||ticket.owner!=mock_pending_ticket.owner||
       ticket.generation!=mock_pending_ticket.generation)return LIE_INVALID;
    ++mock_gdn_abort_calls;return LIE_OK;
}
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_span status,lie_error *e) {
    (void)e;if(!s||ticket.owner!=s||ticket.generation!=s->status.generation||
       s->status.phase!=LIE_QWEN_STATE_ACTIVE)return LIE_INVALID;
    if(status.data?status.bytes!=sizeof(uint32_t):status.bytes!=0)return LIE_INVALID;
    ++mock_seal_calls;mock_sealed_status=status;
    s->status.cancelled=!status.data;s->status.phase=LIE_QWEN_STATE_SEALED;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_compute_enqueue(
    const lie_cuda_qwen4exp_compute_args *a,lie_error *e) {
    if(!a)return LIE_INVALID;
    ++mock_enqueue_calls;
    if(mock_enqueue_status!=LIE_OK&&e)
        memcpy(e->message,"mock enqueue failure",sizeof("mock enqueue failure"));
    return mock_enqueue_status;
}
lie_status lie_cuda_qwen4exp_compute_validate(
    const lie_cuda_qwen4exp_compute_args *a,
    lie_cuda_qwen4exp_compute_sizes *out,lie_error *e) {
    (void)e;if(!a||!out||a->decoder.ple_cohort==NULL||
       a->decoder.ple!=&a->decoder.ple_cohort->layer||
       a->embedding.rows!=a->decoder.rows||a->head.mixer.rows!=a->decoder.rows||
       a->decoder.mode!=LIE_CUDA_QMM_DECODE||
       a->ple_words_host.bytes<(uint64_t)a->decoder.rows*16u*160u*2u)
        return LIE_INVALID;
    ++mock_compute_validate_calls;
    if(mock_compute_validate_status!=LIE_OK)return mock_compute_validate_status;
    memset(out,0,sizeof(*out));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_qsa_cohort_upload(
    lie_row_tables_span host_ints,lie_row_tables_span host_pointers,
    lie_row_tables_span host_capacities,lie_cuda_span device_ints,
    lie_cuda_span device_pointers,lie_cuda_span device_capacities,
    const lie_row_tables_info *layout,void *stream,lie_error *e) {
    (void)e;
    assert(host_ints.data&&host_pointers.data&&host_capacities.data&&
        device_ints.data&&device_pointers.data&&device_capacities.data&&
        layout&&layout->streams==2u&&layout->layers==12u&&stream);
    ++mock_qsa_upload_calls;return mock_qsa_upload_status;
}
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_ticket ticket,uint32_t *done,lie_error *e) {
    (void)e;if(!s||!done||ticket.owner!=s||ticket.generation!=s->status.generation)
        return LIE_INVALID;
    if(s->status.phase==LIE_QWEN_STATE_SEALED) {
        if(mock_event_pending_polls) {--mock_event_pending_polls;*done=0;return LIE_OK;}
        s->status.phase=LIE_QWEN_STATE_READY;*done=1;return LIE_OK;
    }
    if(s->status.phase==LIE_QWEN_STATE_READY) {*done=1;return LIE_OK;}
    if(s->status.phase==LIE_QWEN_STATE_COMMITTING) {
        if(mock_commit_pending_polls) {--mock_commit_pending_polls;*done=0;return LIE_OK;}
        s->status.position+=s->status.rows;s->status.current^=1u;
        s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;*done=1;return LIE_OK;
    }
    return LIE_INVALID;
}
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_ticket ticket,uint32_t accept,lie_error *e) {
    (void)e;if(!s||ticket.owner!=s||ticket.generation!=s->status.generation||
       s->status.phase!=LIE_QWEN_STATE_READY||accept>1u)return LIE_INVALID;
    if(!accept) {
        ++mock_discard_calls;s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;
        return LIE_OK;
    }
    ++mock_accept_calls;
    if(mock_async_commit) {s->status.phase=LIE_QWEN_STATE_COMMITTING;return LIE_OK;}
    s->status.position+=s->status.rows;s->status.current^=1u;
    s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}

static lie_cuda_span span(uintptr_t p,uint64_t bytes) {
    return (lie_cuda_span){(void *)p,bytes};
}
static void test_gdn_cohort_states(const lie_qwen4exp_gguf *model) {
    struct lie_cuda_qwen_state peer=state;
    lie_cuda_qwen_layer_state peer_layers[LAYERS];
    memcpy(peer_layers,state_layers,sizeof(peer_layers));
    for(uint32_t i=0;i<RECURRENT;++i) {
        peer_layers[i].recurrent[0].data=(void *)((uintptr_t)peer_layers[i].recurrent[0].data+UINT64_C(0x400000000));
        peer_layers[i].recurrent[1].data=(void *)((uintptr_t)peer_layers[i].recurrent[1].data+UINT64_C(0x400000000));
        peer_layers[i].convolution[0].data=(void *)((uintptr_t)peer_layers[i].convolution[0].data+UINT64_C(0x400000000));
        peer_layers[i].convolution[1].data=(void *)((uintptr_t)peer_layers[i].convolution[1].data+UINT64_C(0x400000000));
    }
    peer.status=(lie_cuda_qwen_state_status){.position=17u,.rows=1u,.current=0u,
        .generation=52u,.phase=LIE_QWEN_STATE_ACTIVE};
    peer.view.layers=peer_layers;peer.view.rows=1u;peer.view.current=0u;
    lie_cuda_qwen_state *states[]={&state,&peer};
    lie_cuda_qwen_state_ticket tickets[]={{&state,state.status.generation},{&peer,52u}};
    const uint64_t ids[]={3u,9u};
    uint32_t banks[2u*LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    for(uint32_t i=0;i<LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS;++i) {
        banks[i]=0u;banks[LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS+i]=1u;
    }
    lie_cuda_qwen4exp_gdn_cohort_state output[2];
    memset(output,0x5a,sizeof(output));
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_states(model,states,tickets,ids,banks,2u,
        output,2u,NULL)==LIE_OK);
    assert(output[0].pending.id==3u&&output[1].pending.id==9u);
    assert(output[0].pending.convolution.data==output[0].convolution);
    assert(output[0].pending.recurrent.data==output[0].recurrent);
    assert(output[0].convolution[0].data==state_layers[0].convolution[0].data);
    assert(output[1].recurrent[0].data==peer_layers[0].recurrent[1].data);
    assert(output[0].pending.convolution.bytes==RECURRENT*sizeof(lie_cuda_span));
    lie_cuda_qwen4exp_gdn_cohort_state before[2];memcpy(before,output,sizeof(output));
    const uint64_t duplicate_ids[]={3u,3u};
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_states(model,states,tickets,duplicate_ids,banks,2u,
        output,2u,NULL)==LIE_INVALID);
    assert(memcmp(before,output,sizeof(output))==0);
    tickets[1].generation++;
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_states(model,states,tickets,ids,banks,2u,
        output,2u,NULL)==LIE_INVALID);
    assert(memcmp(before,output,sizeof(output))==0);
    tickets[1].generation--;
    void *peer_bank=peer_layers[0].recurrent[1].data;
    peer_layers[0].recurrent[1].data=state_layers[0].recurrent[0].data;
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_states(model,states,tickets,ids,banks,2u,
        output,2u,NULL)==LIE_INVALID);
    assert(memcmp(before,output,sizeof(output))==0);
    peer_layers[0].recurrent[1].data=peer_bank;

    mock_pending_core.options=(lie_pending_rows_options){
        .max_streams=2u,.max_rows=ROWS+1u,.layers=RECURRENT,
        .memory_budget_bytes=4096u};
    mock_pending_ticket=(lie_pending_rows_ticket){
        .owner=(const lie_pending_rows *)&mock_pending_core,.generation=71u};
    mock_pending_begin_status=LIE_OK;mock_gdn_begin_status=LIE_OK;
    mock_pending_begin_calls=mock_gdn_begin_calls=mock_gdn_abort_calls=0u;
    lie_cuda_qwen4exp_gdn_cohort_state begun[2];
    lie_pending_rows_ticket pending_ticket={0};
    assert(lie_cuda_qwen4exp_gdn_cohort_begin(
        (lie_pending_rows *)&mock_pending_core,&mock_gdn_cycle,model,states,
        tickets,ids,banks,2u,begun,2u,&pending_ticket,NULL)==LIE_OK);
    assert(mock_pending_begin_calls==1u&&mock_gdn_begin_calls==1u&&
        !mock_gdn_abort_calls&&pending_ticket.generation==71u&&
        mock_pending_inputs[0].rows==state.status.rows&&
        mock_pending_inputs[1].rows==peer.status.rows);
    memset(begun,0x3c,sizeof(begun));memcpy(before,begun,sizeof(begun));
    mock_pending_core.options.max_rows=ROWS;
    pending_ticket=(lie_pending_rows_ticket){0};
    assert(lie_cuda_qwen4exp_gdn_cohort_begin(
        (lie_pending_rows *)&mock_pending_core,&mock_gdn_cycle,model,states,
        tickets,ids,banks,2u,begun,2u,&pending_ticket,NULL)==LIE_RESOURCE_LIMIT);
    assert(mock_pending_begin_calls==1u&&!pending_ticket.generation&&
        memcmp(before,begun,sizeof(begun))==0);
    mock_pending_core.options.max_rows=ROWS+1u;
    pending_ticket=(lie_pending_rows_ticket){0};mock_gdn_begin_status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_gdn_cohort_begin(
        (lie_pending_rows *)&mock_pending_core,&mock_gdn_cycle,model,states,
        tickets,ids,banks,2u,begun,2u,&pending_ticket,NULL)==LIE_BACKEND_FAILED);
    assert(mock_gdn_abort_calls==1u&&pending_ticket.generation==71u&&
        memcmp(before,begun,sizeof(begun))==0);

    lie_cuda_span next_conv[2u*RECURRENT],next_recurrent[2u*RECURRENT];
    lie_cuda_span conv_span={next_conv,sizeof(next_conv)};
    lie_cuda_span recurrent_span={next_recurrent,sizeof(next_recurrent)};
    state.status.rows=state.view.rows=1u;
    state.status.current=state.view.current=1u;
    mock_gdn_begin_status=LIE_OK;
    assert(lie_cuda_qwen4exp_gdn_cohort_begin_paired(
        (lie_pending_rows *)&mock_pending_core,&mock_gdn_cycle,model,states,
        tickets,ids,2u,conv_span,recurrent_span,&pending_ticket,NULL)==LIE_OK);
    assert(mock_pending_inputs[0].rows==1u&&mock_pending_inputs[1].rows==1u);
    assert(next_conv[0].data==state_layers[0].convolution[0].data&&
           next_conv[1].data==peer_layers[0].convolution[1].data);
    assert(next_recurrent[2].data==state_layers[1].recurrent[0].data&&
           next_recurrent[3].data==peer_layers[1].recurrent[1].data);
}

static void test_gdn_cohort_layer_bind(const lie_qwen4exp_gguf *model,
    lie_cuda_qwen4exp_decoder_layer *layers) {
    lie_cuda_qwen4exp_gdn_multi_binding bindings[RECURRENT];
    memset(bindings,0,sizeof(bindings));
    for(uint32_t i=0;i<RECURRENT;++i) {
        lie_cuda_qwen4exp_gdn_args *g=&layers[i].operation.recurrent->recurrent;
        uintptr_t base=(uintptr_t)0xA0000000u+(uintptr_t)i*0x1000u;
        g->convolution.encoded=span(base,256u);
        g->a_log.encoded=span(base+0x200u,128u);
        g->dt_bias.encoded=span(base+0x400u,128u);
        g->norm.encoded=span(base+0x600u,256u);
        g->gdn.epsilon=1.0e-5f;
    }
    lie_pending_rows_ticket ticket={.owner=&mock_pending_core,.generation=77u};
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_layers(model,&mock_gdn_cycle,ticket,
        layers,LAYERS,bindings,RECURRENT,NULL)==LIE_OK);
    uint32_t ordinal=0;
    for(uint32_t i=0;i<LAYERS;++i)if(layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
        const lie_cuda_qwen4exp_gdn_multi_binding *b=&bindings[ordinal];
        const lie_cuda_qwen4exp_gdn_args *g=&layers[i].operation.recurrent->recurrent;
        assert(layers[i].operation.recurrent->multi_cycle==b&&
            b->cycle_layer==ordinal&&b->owner==&mock_gdn_cycle&&
            b->ticket.owner==ticket.owner&&b->ticket.generation==ticket.generation&&
            b->weights.conv_w.data==g->convolution.encoded.data&&
            b->weights.a_log.data==g->a_log.encoded.data&&
            b->weights.dt_bias.data==g->dt_bias.encoded.data&&
            b->weights.norm_w.data==g->norm.encoded.data&&
            b->weights.epsilon==g->gdn.epsilon);
        ++ordinal;
    }
    assert(ordinal==RECURRENT);
    lie_cuda_qwen4exp_gdn_multi_binding before[RECURRENT];
    memcpy(before,bindings,sizeof(before));
    const lie_cuda_qwen4exp_gdn_multi_binding *layer_before[RECURRENT];
    for(uint32_t i=0;i<RECURRENT;++i)
        layer_before[i]=layers[i].operation.recurrent->multi_cycle;
    lie_cuda_qwen4exp_gdn_args *last=&layers[RECURRENT-1u].operation.recurrent->recurrent;
    lie_cuda_span saved=last->norm.encoded;last->norm.encoded=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_gdn_cohort_bind_layers(model,&mock_gdn_cycle,ticket,
        layers,LAYERS,bindings,RECURRENT,NULL)==LIE_INVALID);
    assert(!memcmp(before,bindings,sizeof(before)));
    for(uint32_t i=0;i<RECURRENT;++i)
        assert(layers[i].operation.recurrent->multi_cycle==layer_before[i]);
    last->norm.encoded=saved;
}
static void init_descriptors(lie_cuda_qwen4exp_decoder_layer *layers,
    lie_cuda_qwen4exp_ple_args *ple,void *stream,uint32_t kv_bits) {
    memset(model_layers,0,sizeof(model_layers));
    memset(state_layers,0,sizeof(state_layers));
    memset(state_ple,0,sizeof(state_ple));
    memset(recurrent,0,sizeof(recurrent));memset(attention,0,sizeof(attention));
    const uint64_t recurrent_bytes=UINT64_C(48)*128u*128u*4u;
    const uint64_t convolution_bytes=UINT64_C(3)*(2u*16u+48u)*128u*2u;
    const uint64_t kv_row_bytes=kv_bits?UINT64_C(512)*kv_bits/8u:UINT64_C(1024);
    const uint64_t kv_bytes=(uint64_t)CAPACITY*kv_row_bytes;
    const uint64_t scale_bytes=kv_bits?(uint64_t)CAPACITY*32u:2u;
    const uint64_t index_bytes=(uint64_t)CAPACITY*256u;
    const uint64_t pooled_bytes=(uint64_t)(CAPACITY/4u)*256u;
    const uint64_t h_row=(uint64_t)model_config.hidden*model_config.hc_streams*2u;
    const uint64_t pss_row=(uint64_t)(model_config.hc_low_rank/32u)*
        model_config.hc_streams*sizeof(float);
    const lie_cuda_span shared_h=span((uintptr_t)0x60000000u,h_row*ROWS);
    const lie_cuda_span shared_pss=span((uintptr_t)0x61000000u,pss_row*ROWS);
    for(uint32_t i=0;i<LAYERS;++i) {
        uintptr_t base=(uintptr_t)UINT64_C(0x100000000)+(uintptr_t)i*UINT64_C(0x2000000);
        model_layers[i].kind=i<RECURRENT?LIE_QWEN4EXP_RECURRENT:LIE_QWEN4EXP_QSA_ATTENTION;
        if(i<RECURRENT) {
            state_layers[i].recurrent[0]=span(base+0x1000u,recurrent_bytes);
            state_layers[i].recurrent[1]=span(base+0x310000u,recurrent_bytes);
            state_layers[i].convolution[0]=span(base+0x620000u,convolution_bytes);
            state_layers[i].convolution[1]=span(base+0x640000u,convolution_bytes);
            recurrent[i].abi_version=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI;
            recurrent[i].struct_bytes=sizeof(recurrent[i]);
            recurrent[i].attention_readout.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI;
            recurrent[i].attention_readout.struct_bytes=sizeof(recurrent[i].attention_readout);
            recurrent[i].attention_readout.stream=stream;
            recurrent[i].attention_readout.h=shared_h;
            recurrent[i].attention_readout.pss=shared_pss;
            recurrent[i].recurrent.stream=stream;
            recurrent[i].recurrent.gdn.stream=stream;
            recurrent[i].attention_writeback.stream=stream;
            recurrent[i].ffn.readout.stream=stream;
            recurrent[i].ffn.moe.stream=stream;
            recurrent[i].ffn.grouped_writeback.stream=stream;
            recurrent[i].recurrent.status=span(base+0x650000u,sizeof(uint32_t));
            recurrent[i].recurrent.gdn.buffers[LIE_GDN_STATE_IN]=span(0xdead0000u,4);
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=model_layers[i].kind,
                .operation.recurrent=&recurrent[i]};
        } else {
            state_layers[i].k=span(base+0x100000u,kv_bytes);
            state_layers[i].v=span(base+0x220000u,kv_bytes);
            state_layers[i].k_scales=span(base+0x340000u,scale_bytes);
            state_layers[i].v_scales=span(base+0x360000u,scale_bytes);
            state_layers[i].index_keys=span(base+0x380000u,index_bytes);
            state_layers[i].pooled=span(base+0x400000u,pooled_bytes);
            attention[i].abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI;
            attention[i].struct_bytes=sizeof(attention[i]);
            attention[i].attention_readout.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI;
            attention[i].attention_readout.struct_bytes=sizeof(attention[i].attention_readout);
            attention[i].attention_readout.stream=stream;
            attention[i].attention_readout.h=shared_h;
            attention[i].attention_readout.pss=shared_pss;
            attention[i].attention.stream=stream;attention[i].attention.rows=64;
            attention[i].attention.prep.stream=stream;attention[i].attention.prep.bits=kv_bits;
            attention[i].attention.index.stream=stream;
            attention[i].attention.selection.stream=stream;
            attention[i].attention.attention.stream=stream;
            attention[i].attention.attention.bits=kv_bits;
            attention[i].attention.gate.stream=stream;
            attention[i].attention.tile_rows=4;
            attention[i].attention.tile_control=span(base+0x500000u,8);
            attention[i].attention_writeback.stream=stream;
            attention[i].ffn.readout.stream=stream;attention[i].ffn.moe.stream=stream;
            attention[i].ffn.grouped_writeback.stream=stream;
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=model_layers[i].kind,
                .operation.attention=&attention[i]};
        }
    }
    const uint64_t tail_bytes=(uint64_t)3u*3u*4u*2560u*2u;
    state_ple[0].tail[0]=span(0x70000000u,tail_bytes);
    state_ple[0].tail[1]=span(0x71000000u,tail_bytes);
    state=(lie_cuda_qwen_state){
        .status={.position=1024,.rows=ROWS,.current=1,.generation=42,
            .phase=LIE_QWEN_STATE_ACTIVE},
        .view={.stream=stream,.position=span(0x80000000u,4),
            .ids=span(0x80001000u,256),.layers=state_layers,.ple=state_ple,
            .rows=ROWS,.current=1},
        .config=state_config,
        .options={.capacity=262144,.max_rows=64,.kv_bits=kv_bits},
        .cache_capacity=CAPACITY};
    *ple=(lie_cuda_qwen4exp_ple_args){
        .abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI,.struct_bytes=sizeof(*ple),
        .ple={.abi_version=LIE_CUDA_PLE_ABI,.struct_bytes=sizeof(ple->ple),
            .rows=64,.stream=stream},
        .tail_candidate=span((uintptr_t)0x90002000u,tail_bytes)};
    ple->ple.buffers[LIE_PLE_H]=shared_h;
    ple->ple.buffers[LIE_PLE_OUT]=shared_h;
    ple->ple.buffers[LIE_PLE_TAIL]=span((uintptr_t)0x90001000u,tail_bytes);
}

static void init_config(void) {
    model_config=(lie_qwen4exp_config){.hidden=2560,.vocabulary=320000,
        .context_length=262144,.stored_layers=49,.trunk_layers=LAYERS,
        .predictor_layers=1,.experts=512,.experts_used=10,.expert_width=2560,
        .shared_expert_width=10240,.hc_streams=4,.hc_low_rank=320,
        .attention_heads=24,.attention_kv_heads=2,.attention_key_length=256,
        .attention_value_length=256,.rope_dimension=64,.ssm_conv_kernel=4,
        .ssm_state_size=128,.ssm_group_count=16,.ssm_time_step_rank=48,
        .qsa_heads=4,.qsa_key_length=128,.qsa_top_k=2048,
        .full_attention_layers=12,.recurrent_layers=36,.rms_epsilon=1e-6,
        .rope_freq_base=1000000,.ple_layer=17,.ple_dimension=160,.ple_kernel=4,
        .ple_ngram_size=3,.ple_heads_per_ngram=8,.ple_heads=16,.ple_eos=2};
    state_config=(lie_qwen_mlx_config){
        .hidden=2560,.layers=LAYERS,.vocab=320000,.context=262144,
        .heads=24,.kv_heads=2,.head_dim=256,.rotary_dim=64,
        .rms_epsilon=1e-6,.rope_theta=1000000,.key_heads=16,.value_heads=48,
        .key_dim=128,.value_dim=128,.conv_kernel=4,.experts=512,.top_k=10,
        .moe_width=2560,.shared_width=10240,.hc_streams=4,.hc_lowrank=320,
        .index_heads=4,.index_kv_heads=1,.index_dim=128,.index_budget=2048,
        .index_ratio=4,.ple_count=1,.ple_layers={17},.ple_dim=160,.ple_kernel=4,
        .ngram_size=3,.ngram_heads=8,.ple_eos=2};
    for(uint32_t i=0;i<LAYERS;++i) {
        model_layers[i].kind=i<RECURRENT?LIE_QWEN4EXP_RECURRENT:LIE_QWEN4EXP_QSA_ATTENTION;
        state_config.layer_types[i]=i<RECURRENT?LIE_QWEN_LINEAR:LIE_QWEN_ATTENTION;
    }
}

int main(void) {
    init_config();struct lie_qwen4exp_gguf model={0};int stream_marker;
    lie_cuda_qwen4exp_decoder_layer layers[LAYERS];lie_cuda_qwen4exp_ple_args ple;
    init_descriptors(layers,&ple,&stream_marker,8);
    test_gdn_cohort_layer_bind(&model,layers);
    test_gdn_cohort_states(&model);
    {
        state.status.rows=2u;state.view.rows=2u;
        struct lie_cuda_qwen_state peer;
        lie_cuda_qwen_ple_state peer_ple[1]={{{
            span(0x72000000u,(uint64_t)3u*3u*4u*2560u*2u),
            span(0x73000000u,(uint64_t)3u*3u*4u*2560u*2u)}}};
        peer=state;peer.status=(lie_cuda_qwen_state_status){.position=77,.rows=1,
            .current=0,.generation=51,.phase=LIE_QWEN_STATE_ACTIVE};
        peer.view.rows=1;peer.view.current=0;peer.view.ple=peer_ple;
        lie_cuda_qwen_state *members[]={&state,&peer};
        lie_cuda_qwen_state_ticket tickets[]={{&state,42},{&peer,51}};
        uint32_t kept[]={1,0};
        lie_cuda_span statuses[]={span(0x74000000u,4),span(0x74000010u,4)};
        lie_cuda_qwen4exp_ple_cohort_segment segments[2]={{0}};
        lie_cuda_qwen4exp_ple_cohort_args cohort={
            .abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI,
            .struct_bytes=sizeof(cohort),.segment_count=2,.segments=segments,
            .layer={.abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI,
                .struct_bytes=sizeof(cohort.layer),
                .ple={.abi_version=LIE_CUDA_PLE_ABI,
                    .struct_bytes=sizeof(cohort.layer.ple),.rows=64,
                    .stream=&stream_marker}}};
        assert(lie_cuda_qwen4exp_ple_cohort_bind_states(&model,members,
            tickets,kept,statuses,2,&cohort,NULL)==LIE_OK);
        assert(mock_cohort_validate_calls==1u&&cohort.layer.ple.rows==3u&&
            segments[0].row_offset==0u&&segments[0].rows==2u&&
            segments[0].keep==1u&&segments[0].tail.data==state_ple[0].tail[1].data&&
            segments[0].candidate.data==state_ple[0].tail[0].data&&
            segments[1].row_offset==2u&&segments[1].rows==1u&&
            segments[1].tail.data==peer_ple[0].tail[0].data&&
            segments[1].candidate.data==peer_ple[0].tail[1].data&&
            segments[1].status.data==statuses[1].data);
        tickets[1].generation++;
        lie_cuda_qwen4exp_ple_cohort_segment preserved=segments[0];
        assert(lie_cuda_qwen4exp_ple_cohort_bind_states(&model,members,
            tickets,kept,statuses,2,&cohort,NULL)==LIE_INVALID);
        assert(!memcmp(&preserved,&segments[0],sizeof(preserved)));
        state.status.rows=ROWS;state.view.rows=ROWS;
    }
    {
        struct lie_cuda_qwen_state peer;
        lie_cuda_qwen_layer_state peer_layers[LAYERS];
        lie_cuda_qwen_ple_state peer_ple[1];
        lie_cuda_qwen4exp_gdn_multi_binding cycle_bindings[LAYERS]={0};
        lie_cuda_gdn_cycle *cycle_owner=(lie_cuda_gdn_cycle *)(uintptr_t)0x77000000u;
        lie_cuda_attn_multi_binding multi_bindings[model_config.full_attention_layers];
        lie_cuda_attn_multi_storage_binding storage_bindings[model_config.full_attention_layers];
        lie_row_tables_segment table_segments[2]={0};
        lie_row_pointer_loan table_loans[2][12u*6u];
        lie_cuda_span position_spans[2],dummy_device_i32=span(0x75000000u,8192u);
        lie_cuda_span dummy_device_ptrs=span(0x75010000u,16384u);
        uint32_t cache_capacities[2]={CAPACITY,CAPACITY/2u};
        _Alignas(16) uint8_t host_table_i32[8192],host_table_pointers[16384];
        lie_row_tables_info table_info={0};
        memcpy(peer_layers,state_layers,sizeof(peer_layers));
        memcpy(peer_ple,state_ple,sizeof(peer_ple));
        for(uint32_t layer=RECURRENT;layer<LAYERS;++layer) {
            uintptr_t base=(uintptr_t)0x200000000u+(uintptr_t)layer*0x200000u;
            const uint64_t kv_bytes=(uint64_t)(CAPACITY/2u)*512u;
            peer_layers[layer].k=span(base+0x1000u,kv_bytes);
            peer_layers[layer].v=span(base+0x81000u,kv_bytes);
            peer_layers[layer].k_scales=span(base+0x101000u,(uint64_t)(CAPACITY/2u)*32u);
            peer_layers[layer].v_scales=span(base+0x121000u,(uint64_t)(CAPACITY/2u)*32u);
            peer_layers[layer].index_keys=span(base+0x141000u,(uint64_t)(CAPACITY/2u)*256u);
            peer_layers[layer].pooled=span(base+0x1c1000u,(uint64_t)(CAPACITY/8u)*256u);
        }
        peer=state;peer.status=(lie_cuda_qwen_state_status){.position=77u,.rows=1u,
            .current=0u,.generation=51u,.phase=LIE_QWEN_STATE_ACTIVE};
        int32_t state_tokens[]={123u},peer_tokens[]={456u};
        int32_t state_history[]={17u,18u},peer_history[]={27u,28u};
        peer.cache_capacity=CAPACITY/2u;
        peer.view.position=span(0x76000000u,4u);peer.view.rows=1u;
        peer.view.current=0u;peer.view.layers=peer_layers;peer.view.ple=peer_ple;
        peer.view.tokens=peer_tokens;peer.view.history=peer_history;
        peer.view.history_tokens=2u;
        state.status=(lie_cuda_qwen_state_status){.position=1024u,.rows=1u,
            .current=1u,.generation=42u,.phase=LIE_QWEN_STATE_ACTIVE};
        state.view.rows=1u;state.view.current=1u;
        state.view.tokens=state_tokens;state.view.history=state_history;
        state.view.history_tokens=2u;
        lie_cuda_qwen_state *members[]={&state,&peer};
        lie_cuda_qwen_state_ticket tickets[]={{&state,42u},{&peer,51u}};
        int32_t joined_tokens[2]={-1,-1};uint32_t joined_ple[32],ple_scratch[32];
        uint32_t joined_rows=0,joined_ple_count=0;
        assert(lie_cuda_qwen4exp_cohort_inputs_build(&model,members,tickets,2u,
            joined_tokens,2u,joined_ple,32u,ple_scratch,32u,&joined_rows,
            &joined_ple_count,NULL)==LIE_OK);
        assert(joined_rows==2u&&joined_ple_count==32u&&
            joined_tokens[0]==state_tokens[0]&&joined_tokens[1]==peer_tokens[0]);
        lie_qwen_ngram_options ngram;assert(lie_qwen4exp_ngram_options(&model,&ngram,NULL)==LIE_OK);
        uint32_t expected_state[16],expected_peer[16];int32_t tail[2];
        const int32_t state_lags[]={state_history[1],state_history[0]};
        const int32_t peer_lags[]={peer_history[1],peer_history[0]};
        assert(lie_qwen_ngram_plan(&ngram,state_lags,2u,state_tokens,1u,
            expected_state,16u,tail,2u));
        assert(lie_qwen_ngram_plan(&ngram,peer_lags,2u,peer_tokens,1u,
            expected_peer,16u,tail,2u));
        assert(!memcmp(joined_ple,expected_state,sizeof(expected_state))&&
            !memcmp(joined_ple+16u,expected_peer,sizeof(expected_peer)));
        int32_t joined_tokens_before[2];uint32_t joined_ple_before[32];
        memcpy(joined_tokens_before,joined_tokens,sizeof(joined_tokens));
        memcpy(joined_ple_before,joined_ple,sizeof(joined_ple));
        joined_rows=73u;joined_ple_count=91u;peer_tokens[0]=-1;
        assert(lie_cuda_qwen4exp_cohort_inputs_build(&model,members,tickets,2u,
            joined_tokens,2u,joined_ple,32u,ple_scratch,32u,&joined_rows,
            &joined_ple_count,NULL)==LIE_INVALID);
        assert(joined_rows==73u&&joined_ple_count==91u&&
            !memcmp(joined_tokens_before,joined_tokens,sizeof(joined_tokens))&&
            !memcmp(joined_ple_before,joined_ple,sizeof(joined_ple)));
        peer_tokens[0]=456;
        lie_cuda_qwen4exp_qsa_cohort_resources qsa_resources={
            .abi_version=LIE_CUDA_QWEN4EXP_QSA_COHORT_RESOURCES_ABI,
            .struct_bytes=sizeof(qsa_resources),
            .bindings=multi_bindings,.binding_capacity=model_config.full_attention_layers,
            .storage=storage_bindings,.storage_capacity=model_config.full_attention_layers,
            .segments=table_segments,.segment_capacity=2u,
            .loans=&table_loans[0][0],.loan_capacity=2u*12u*6u,
            .positions=position_spans,.position_capacity=2u,
            .capacities=cache_capacities,.capacity_capacity=2u,
            .host_ints={host_table_i32,sizeof(host_table_i32)},
            .host_pointers={host_table_pointers,sizeof(host_table_pointers)},
            .host_capacities={cache_capacities,sizeof(cache_capacities)},
            .device_ints=dummy_device_i32,.device_pointers=dummy_device_ptrs,
            .device_capacities=span(0x75020000u,8u*sizeof(uint32_t))};
        mock_qsa_upload_status=LIE_OK;mock_qsa_upload_calls=0;
        assert(lie_cuda_qwen4exp_qsa_cohort_prepare(&model,members,tickets,2u,
            layers,LAYERS,&qsa_resources,NULL)==LIE_OK);
        table_info=qsa_resources.layout;
        assert(mock_qsa_upload_calls==1u);
        assert(table_info.streams==2u&&table_info.layers==12u&&
            table_info.pointer_fields==6u&&table_info.rows==2u&&
            cache_capacities[0]==CAPACITY&&cache_capacities[1]==CAPACITY/2u&&
            position_spans[0].data==state.view.position.data&&
            position_spans[1].data==peer.view.position.data);
        const int32_t *packed_i32=(const int32_t *)host_table_i32;
        const int64_t *packed_pointers=(const int64_t *)host_table_pointers;
        assert(packed_i32[table_info.positions]==1024&&
            packed_i32[table_info.positions+1u]==77&&
            packed_i32[table_info.stream_ids]==0&&
            packed_i32[table_info.stream_ids+1u]==1&&
            packed_i32[table_info.first]==1024&&packed_i32[table_info.first+1u]==77&&
            packed_i32[table_info.counts]==1&&packed_i32[table_info.counts+1u]==1);
        assert(packed_pointers[0]==(int64_t)(uintptr_t)state_layers[RECURRENT].k.data&&
            packed_pointers[1]==(int64_t)(uintptr_t)peer_layers[RECURRENT].k.data);
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_layers(&model,layers,LAYERS,
            storage_bindings,model_config.full_attention_layers,2u,NULL)==LIE_OK);
        for(uint32_t q=0;q<model_config.full_attention_layers;++q)
            assert(attention[RECURRENT+q].multi_storage==&storage_bindings[q]&&
                storage_bindings[q].device_capacities.bytes==sizeof(cache_capacities));
        lie_cuda_span capacities_allocation=qsa_resources.device_capacities;
        assert(capacities_allocation.bytes==8u*sizeof(uint32_t));
        qsa_resources.device_capacities.bytes=sizeof(uint32_t);
        assert(lie_cuda_qwen4exp_qsa_cohort_prepare(&model,members,tickets,2u,
            layers,LAYERS,&qsa_resources,NULL)==LIE_BUFFER_SMALL);
        assert(mock_qsa_upload_calls==1u);
        qsa_resources.device_capacities=capacities_allocation;
        const lie_cuda_attn_multi_storage_binding *attached_before[12];
        for(uint32_t q=0;q<model_config.full_attention_layers;++q)
            attached_before[q]=attention[RECURRENT+q].multi_storage;
        multi_bindings[11].layer=10u;
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_layers(&model,layers,LAYERS,
            storage_bindings,model_config.full_attention_layers,2u,NULL)==LIE_INVALID);
        for(uint32_t q=0;q<model_config.full_attention_layers;++q)
            assert(attention[RECURRENT+q].multi_storage==attached_before[q]);
        multi_bindings[11].layer=11u;
        mock_qsa_upload_status=LIE_BACKEND_FAILED;
        lie_row_tables_info layout_before=qsa_resources.layout;
        assert(lie_cuda_qwen4exp_qsa_cohort_prepare(&model,members,tickets,2u,
            layers,LAYERS,&qsa_resources,NULL)==LIE_BACKEND_FAILED);
        assert(mock_qsa_upload_calls==2u&&
            !memcmp(&layout_before,&qsa_resources.layout,sizeof(layout_before)));
        for(uint32_t q=0;q<model_config.full_attention_layers;++q)
            assert(attention[RECURRENT+q].multi_storage==attached_before[q]);
        mock_qsa_upload_status=LIE_OK;
        lie_cuda_attn_multi_binding bindings_before[12];
        lie_cuda_attn_multi_storage_binding storage_before[12];
        lie_row_tables_segment segments_before[2];
        lie_row_pointer_loan loans_before[2][12u*6u];
        lie_cuda_span positions_before[2];uint32_t capacities_before[2];
        lie_row_tables_info info_before=table_info;
        uint8_t host_i32_before[sizeof(host_table_i32)];
        uint8_t host_pointers_before[sizeof(host_table_pointers)];
        memcpy(bindings_before,multi_bindings,sizeof(bindings_before));
        memcpy(storage_before,storage_bindings,sizeof(storage_before));
        memcpy(segments_before,table_segments,sizeof(segments_before));
        memcpy(loans_before,table_loans,sizeof(loans_before));
        memcpy(positions_before,position_spans,sizeof(positions_before));
        memcpy(capacities_before,cache_capacities,sizeof(capacities_before));
        memcpy(host_i32_before,host_table_i32,sizeof(host_i32_before));
        memcpy(host_pointers_before,host_table_pointers,sizeof(host_pointers_before));
        int other_stream=0;peer.view.stream=&other_stream;
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_tables(&model,members,tickets,2u,
            multi_bindings,model_config.full_attention_layers,
            storage_bindings,model_config.full_attention_layers,
            table_segments,2u,&table_loans[0][0],2u*12u*6u,
            position_spans,2u,cache_capacities,2u,
            (lie_row_tables_span){host_table_i32,sizeof(host_table_i32)},
            (lie_row_tables_span){host_table_pointers,sizeof(host_table_pointers)},
            dummy_device_i32,dummy_device_ptrs,
            span(0x75020000u,sizeof(cache_capacities)),&table_info,NULL)==LIE_INVALID);
        assert(!memcmp(bindings_before,multi_bindings,sizeof(bindings_before))&&
            !memcmp(storage_before,storage_bindings,sizeof(storage_before))&&
            !memcmp(segments_before,table_segments,sizeof(segments_before))&&
            !memcmp(loans_before,table_loans,sizeof(loans_before))&&
            !memcmp(positions_before,position_spans,sizeof(positions_before))&&
            !memcmp(capacities_before,cache_capacities,sizeof(capacities_before))&&
            !memcmp(&info_before,&table_info,sizeof(table_info))&&
            !memcmp(host_i32_before,host_table_i32,sizeof(host_i32_before))&&
            !memcmp(host_pointers_before,host_table_pointers,sizeof(host_pointers_before)));
        peer.view.stream=state.view.stream;
        for(uint32_t layer=0;layer<model_config.full_attention_layers;++layer) {
            uint32_t q=layer;
            attention[RECURRENT+layer].multi_storage=&storage_bindings[q];
        }
        for(uint32_t layer=RECURRENT;layer<LAYERS;++layer) {
            uint32_t q=layer-RECURRENT;
            assert(multi_bindings[q].layer==q&&
                multi_bindings[q].tables.segments.data==table_segments&&
                multi_bindings[q].positions.data==position_spans&&
                storage_bindings[q].capacities.data==cache_capacities);
        }
        for(uint32_t layer=0;layer<RECURRENT;++layer) {
            cycle_bindings[layer]=(lie_cuda_qwen4exp_gdn_multi_binding){
                .abi_version=LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI,
                .struct_bytes=sizeof(cycle_bindings[layer]),.cycle_layer=layer,
                .owner=cycle_owner,.ticket={.owner=(const lie_pending_rows *)cycle_owner,
                    .generation=9u}};
            recurrent[layer].multi_cycle=&cycle_bindings[layer];
            recurrent[layer].recurrent.rows=64u;
            recurrent[layer].recurrent.gdn.rows=64u;
            recurrent[layer].attention_readout.rows=64u;
            recurrent[layer].attention_writeback.rows=64u;
            recurrent[layer].ffn.readout.rows=64u;
            recurrent[layer].ffn.moe.rows=64u;
            recurrent[layer].ffn.grouped_writeback.rows=64u;
        }
        for(uint32_t layer=RECURRENT;layer<LAYERS;++layer) {
            attention[layer].attention.rows=64u;
            attention[layer].attention.tile_rows=0u;
            /* Immutable cohort bootstrap has no per-State cache loans. */
            attention[layer].attention.prep.k=(lie_cuda_span){0};
            attention[layer].attention.prep.v=(lie_cuda_span){0};
            attention[layer].attention.prep.index_keys=(lie_cuda_span){0};
            attention[layer].attention.index.keys=(lie_cuda_span){0};
            attention[layer].attention.index.pooled=(lie_cuda_span){0};
            /* The shared arena was reserved before the cohort picked short cache loans. */
            attention[layer].attention.index.scores=
                attention[layer].attention.selection.scores=span(0x76004000u,8192u);
            attention[layer].attention.attention.k=(lie_cuda_span){0};
            attention[layer].attention.attention.v=(lie_cuda_span){0};
            attention[layer].attention.tile_control=(lie_cuda_span){0};
            attention[layer].attention.prep.rows=64u;
            attention[layer].attention.index.rows=64u;
            attention[layer].attention.selection.rows=64u;
            attention[layer].attention.attention.rows=64u;
            attention[layer].attention.gate.rows=64u;
            attention[layer].attention_readout.rows=64u;
            attention[layer].attention_writeback.rows=64u;
            attention[layer].ffn.readout.rows=64u;
            attention[layer].ffn.moe.rows=64u;
            attention[layer].ffn.grouped_writeback.rows=64u;
        }
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_states(&model,members,
            tickets,2,layers,LAYERS,LIE_CUDA_QMM_DECODE,NULL)==LIE_OK);
        assert(attention[RECURRENT].attention.rows==2u&&
            attention[RECURRENT].attention.prep.position.data==state.view.position.data&&
            attention[RECURRENT].attention.index.position.data==state.view.position.data&&
            attention[RECURRENT].attention.tile_rows==0u&&
            attention[RECURRENT].attention.prep.capacity==CAPACITY&&
            attention[RECURRENT].attention.attention.capacity==CAPACITY&&
            recurrent[0].recurrent.rows==2u&&
            recurrent[0].ffn.grouped_writeback.mode==LIE_CUDA_QMM_DECODE&&
            recurrent[0].attention_writeback.mode==LIE_CUDA_QMM_DECODE&&
            recurrent[0].ffn.grouped_writeback.expert_output_f32==1u);
        for(uint32_t layer=RECURRENT;layer<LAYERS;++layer) {
            const lie_cuda_qwen4exp_attention_args *q=&attention[layer].attention;
            assert(q->prep.k.data==state_layers[layer].k.data&&
                q->prep.k.bytes==state_layers[layer].k.bytes&&
                q->attention.k.data==q->prep.k.data&&q->attention.k.bytes==q->prep.k.bytes);
            assert(q->prep.v.data==state_layers[layer].v.data&&q->attention.v.data==q->prep.v.data);
            assert(q->prep.index_keys.data==state_layers[layer].index_keys.data&&
                q->index.keys.data==q->prep.index_keys.data&&
                q->index.pooled.data==state_layers[layer].pooled.data);
            assert(!q->index.scores.data&&!q->index.scores.bytes&&
                !q->selection.scores.data&&!q->selection.scores.bytes);
        }
        lie_cuda_span prior_position=attention[RECURRENT].attention.prep.position;
        tickets[1].generation++;
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_states(&model,members,
            tickets,2,layers,LAYERS,LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
        assert(attention[RECURRENT].attention.prep.position.data==prior_position.data&&
            attention[RECURRENT].attention.rows==2u);
        tickets[1].generation--;
        table_loans[1][0].address++;
        assert(lie_cuda_qwen4exp_qsa_cohort_bind_states(&model,members,
            tickets,2,layers,LAYERS,LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
        assert(attention[RECURRENT].attention.rows==2u);
        table_loans[1][0].address--;

        lie_cuda_qwen4exp_ple_cohort_segment ple_segments[2]={
            {.keep=1u,.status=span(0x78000000u,4u)},
            {.keep=1u,.status=span(0x78000010u,4u)}};
        lie_cuda_qwen4exp_ple_cohort_args ple_cohort={
            .abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI,
            .struct_bytes=sizeof(ple_cohort),.segment_count=2,
            .segments=ple_segments,.layer=ple};
        const uint64_t h_row=(uint64_t)model_config.hidden*model_config.hc_streams*2u;
        const uint64_t pss_row=(uint64_t)(model_config.hc_low_rank/32u)*
            model_config.hc_streams*sizeof(float);
        attention[LAYERS-1u].ffn.readout.normed=span(0x79000000u,20480u);
        attention[LAYERS-1u].ffn.readout.down_logits=span(0x79010000u,1280u);
        attention[LAYERS-1u].ffn.readout.activations=span(0x79020000u,640u);
        attention[LAYERS-1u].ffn.readout.mixed=span(0x79030000u,5120u);
        lie_cuda_qwen4exp_compute_args joined={
            .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,.struct_bytes=sizeof(joined),
            .model=&model,.weights=(const lie_cuda_qwen4exp_weights *)(uintptr_t)0x12345000u,
            .embedding={.abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
                .struct_bytes=sizeof(joined.embedding),
                .output=span((uintptr_t)0x60000000u,h_row*ROWS)},
            .decoder={.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(joined.decoder)},
            .head={.abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,
                .struct_bytes=sizeof(joined.head),
                .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
                    .struct_bytes=sizeof(joined.head.mixer),.rows=64u}},
            .completion_status=span(0x79040000u,4u)};
        ple_cohort.layer.ple.mode=LIE_CUDA_QMM_PREFILL; /* Multi-row bootstrap default. */
        assert(lie_cuda_qwen4exp_compute_bind_cohort(&joined,members,tickets,
            2,layers,LAYERS,&ple_cohort,span(0x79050000u,8u),
            span(0x79060000u,2u*16u*160u*2u),LIE_CUDA_QMM_DECODE,NULL)==LIE_OK);
        assert(ple_cohort.layer.ple.mode==LIE_CUDA_QMM_DECODE);
        assert(mock_compute_validate_calls==1u&&joined.embedding.rows==2u&&
            joined.embedding.ids.data==(void *)(uintptr_t)0x79050000u&&
            joined.decoder.rows==2u&&joined.decoder.layers==layers&&
            joined.decoder.ple_cohort==&ple_cohort&&
            joined.decoder.ple==&ple_cohort.layer&&ple_cohort.layer.ple.rows==2u&&
            ple_segments[1].row_offset==1u&&ple_segments[1].tail.data==peer_ple[0].tail[0].data&&
            joined.head.mixer.rows==2u&&joined.head.mixer.h.bytes==h_row*2u&&
            joined.head.mixer.pss.bytes==pss_row*2u);
        lie_cuda_qwen4exp_compute_args unchanged=joined;
        lie_cuda_qwen4exp_ple_cohort_args unchanged_ple=ple_cohort;
        lie_cuda_qwen4exp_ple_cohort_segment unchanged_segments[2];
        lie_cuda_qwen4exp_recurrent_layer_args unchanged_recurrent[RECURRENT];
        lie_cuda_qwen4exp_attention_layer_args unchanged_attention[LAYERS-RECURRENT];
        memcpy(unchanged_segments,ple_segments,sizeof(unchanged_segments));
        memcpy(unchanged_recurrent,recurrent,sizeof(unchanged_recurrent));
        memcpy(unchanged_attention,attention+RECURRENT,sizeof(unchanged_attention));
        mock_compute_validate_status=LIE_INVALID;
        assert(lie_cuda_qwen4exp_compute_bind_cohort(&joined,members,tickets,
            2,layers,LAYERS,&ple_cohort,span(0x79050000u,8u),
            span(0x79060000u,2u*16u*160u*2u),LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
        mock_compute_validate_status=LIE_OK;
        assert(!memcmp(&joined,&unchanged,sizeof(joined))&&
            !memcmp(&ple_cohort,&unchanged_ple,sizeof(ple_cohort))&&
            !memcmp(ple_segments,unchanged_segments,sizeof(ple_segments))&&
            !memcmp(recurrent,unchanged_recurrent,sizeof(unchanged_recurrent))&&
            !memcmp(attention+RECURRENT,unchanged_attention,sizeof(unchanged_attention)));
        tickets[1].generation++;
        assert(lie_cuda_qwen4exp_compute_bind_cohort(&joined,members,tickets,
            2,layers,LAYERS,&ple_cohort,span(0x79050000u,8u),
            span(0x79060000u,2u*16u*160u*2u),LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
        assert(!memcmp(&joined,&unchanged,sizeof(joined))&&
            joined.decoder.ple_cohort==&ple_cohort);
        init_descriptors(layers,&ple,&stream_marker,8);
    }
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(recurrent[0].attention_readout.rows==ROWS);
    assert(recurrent[0].recurrent.rows==ROWS&&
        recurrent[0].recurrent.gdn.mode==LIE_GDN_PREFILL&&
        recurrent[0].recurrent.gdn.rows==ROWS);
    assert(recurrent[0].recurrent.status.data==(void *)(uintptr_t)0x100650000u&&
        recurrent[0].recurrent.status.bytes==sizeof(uint32_t));
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_IN].data==
        state_layers[0].recurrent[1].data);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_OUT].data==
        state_layers[0].recurrent[0].data);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_CONV_IN].data==
        state_layers[0].convolution[1].data);
    const uint32_t qi=LAYERS-1u;lie_cuda_qwen4exp_attention_args *q=&attention[qi].attention;
    assert(q->prep.position.data==state.view.position.data&&
        q->prep.position.bytes==sizeof(uint32_t));
    assert(q->index.position.data==q->tile_control.data&&
        q->index.position.bytes==sizeof(uint32_t));
    assert(q->selection.position.data==q->tile_control.data&&
        q->selection.position.bytes==sizeof(uint32_t));
    assert(q->attention.position.data==q->tile_control.data&&
        q->attention.position.bytes==sizeof(uint32_t));
    assert(q->prep.k.data==state_layers[qi].k.data&&q->attention.v.data==state_layers[qi].v.data);
    assert(q->prep.k_scales.data==state_layers[qi].k_scales.data&&
        q->attention.v_scales.data==state_layers[qi].v_scales.data);
    assert(q->index.keys.data==state_layers[qi].index_keys.data&&
        q->index.pooled.data==state_layers[qi].pooled.data);
    assert(q->prep.capacity==CAPACITY&&q->index.capacity==CAPACITY&&
        q->selection.capacity==CAPACITY&&q->attention.capacity==CAPACITY);
    assert(q->prep.context==1024u+ROWS&&q->index.context==1024u+ROWS&&
        q->selection.context==1024u+ROWS&&q->attention.context==1024u+ROWS);
    assert(q->prep.rows==ROWS&&q->index.rows==4&&q->selection.rows==4&&
        q->attention.rows==4&&q->gate.rows==ROWS);
    assert(ple.ple.rows==ROWS&&ple.keep==ROWS&&
        ple.ple.buffers[LIE_PLE_TAIL].data==state_ple[0].tail[1].data&&
        ple.tail_candidate.data==state_ple[0].tail[0].data);

    init_descriptors(layers,&ple,&stream_marker,8);
    attention[qi].attention.tile_control.bytes=sizeof(uint32_t);
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_INVALID);
    assert(attention[qi].attention.index.position.data==NULL&&
        attention[qi].attention.selection.position.data==NULL&&
        attention[qi].attention.attention.position.data==NULL);

    init_descriptors(layers,&ple,&stream_marker,8);
    const uint64_t h_row=(uint64_t)model_config.hidden*model_config.hc_streams*2u;
    const uint64_t pss_row=(uint64_t)(model_config.hc_low_rank/32u)*
        model_config.hc_streams*sizeof(float);
    lie_cuda_qwen4exp_compute_args compute={
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,
        .struct_bytes=sizeof(compute),.model=&model,
        .weights=(const lie_cuda_qwen4exp_weights *)(uintptr_t)0x12345000u,
        .embedding={.abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
            .struct_bytes=sizeof(compute.embedding),
            .output=span((uintptr_t)0x60000000u,h_row*ROWS)},
        .decoder={.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
            .struct_bytes=sizeof(compute.decoder)},
        .head={.abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,
            .struct_bytes=sizeof(compute.head),
            .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
                .struct_bytes=sizeof(compute.head.mixer),.rows=1}}
    };
    assert(lie_cuda_qwen4exp_compute_bind_state(&compute,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(attention[qi].attention.prep.position.data==state.view.position.data&&
        attention[qi].attention.index.position.data==
            attention[qi].attention.tile_control.data&&
        attention[qi].attention.selection.position.data==
            attention[qi].attention.tile_control.data&&
        attention[qi].attention.attention.position.data==
            attention[qi].attention.tile_control.data);
    assert(compute.embedding.rows==ROWS&&compute.embedding.vocabulary==320000u&&
        compute.embedding.hidden==2560u&&compute.embedding.copies==4u&&
        compute.embedding.ids.data==state.view.ids.data&&
        compute.embedding.stream==state.view.stream);
    assert(compute.decoder.rows==ROWS&&compute.decoder.layer_count==LAYERS&&
        compute.decoder.layers==layers&&compute.decoder.ple==&ple&&
        compute.decoder.mode==LIE_CUDA_QMM_PREFILL&&compute.head.mixer.mode==LIE_CUDA_QMM_PREFILL);
    assert(compute.head.mixer.rows==1u&&compute.head.mixer.stream==state.view.stream&&
        compute.head.mixer.h.data==(void *)((uintptr_t)0x60000000u+
            (ROWS-1u)*h_row)&&compute.head.mixer.h.bytes==h_row&&
        compute.head.mixer.pss.data==(void *)((uintptr_t)0x61000000u+
            (ROWS-1u)*pss_row)&&compute.head.mixer.pss.bytes==pss_row);

    /* Workspace binding fills these spans after the initial state bind; the
     * runtime binds state again so the final head refreshes its FFN scratch loans. */
    attention[qi].ffn.readout.normed=span((uintptr_t)0xa1000000u,20480u);
    attention[qi].ffn.readout.down_logits=span((uintptr_t)0xa2000000u,1280u);
    attention[qi].ffn.readout.activations=span((uintptr_t)0xa3000000u,640u);
    attention[qi].ffn.readout.mixed=span((uintptr_t)0xa4000000u,5120u);
    assert(lie_cuda_qwen4exp_compute_bind_state(&compute,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(compute.head.mixer.normed.data==attention[qi].ffn.readout.normed.data&&
        compute.head.mixer.down_logits.data==attention[qi].ffn.readout.down_logits.data&&
        compute.head.mixer.activations.data==attention[qi].ffn.readout.activations.data&&
        compute.head.mixer.mixed.data==attention[qi].ffn.readout.mixed.data&&
        !compute.head.mixer.up_output.data);

    init_descriptors(layers,&ple,&stream_marker,8);
    compute.embedding.ids=(lie_cuda_span){0};compute.embedding.rows=0;
    compute.decoder.rows=0;compute.head.mixer.rows=ROWS;
    assert(lie_cuda_qwen4exp_compute_bind_state(&compute,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(compute.head.mixer.rows==ROWS&&
        compute.head.mixer.h.data==(void *)(uintptr_t)0x60000000u&&
        compute.head.mixer.h.bytes==h_row*ROWS&&
        compute.head.mixer.pss.data==(void *)(uintptr_t)0x61000000u&&
        compute.head.mixer.pss.bytes==pss_row*ROWS);

    init_descriptors(layers,&ple,&stream_marker,8);
    compute.embedding.ids=(lie_cuda_span){0};compute.embedding.rows=0;
    compute.decoder.rows=0;compute.head.mixer.rows=1;
    compute.embedding.output.bytes--;
    lie_cuda_span prior_state_in=recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_IN];
    assert(lie_cuda_qwen4exp_compute_bind_state(&compute,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_INVALID);
    assert(!compute.embedding.ids.data&&compute.embedding.rows==0&&
        compute.decoder.rows==0&&
        recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_IN].data==prior_state_in.data);

    init_descriptors(layers,&ple,&stream_marker,8);
    state.status.rows=1;state.view.rows=1;
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(recurrent[0].recurrent.gdn.mode==LIE_GDN_DECODE&&
        recurrent[0].recurrent.rows==1&&
        recurrent[0].recurrent.gdn.rows==1);
    assert(attention[LAYERS-1u].attention.tile_rows==1&&
        attention[LAYERS-1u].attention.selection.rows==1);
    for(uint32_t i=0;i<LAYERS;++i)
        assert((i<RECURRENT?recurrent[i].ffn.grouped_writeback.expert_output_f32:
            attention[i].ffn.grouped_writeback.expert_output_f32)==1u);

    /* Explicit one-row prefill must override the legacy row convention. */
    assert(lie_cuda_qwen4exp_decoder_bind_state_mode(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,LIE_CUDA_QMM_PREFILL,NULL)==LIE_OK);
    assert(recurrent[0].recurrent.gdn.mode==LIE_GDN_PREFILL&&ple.ple.mode==LIE_CUDA_QMM_PREFILL);
    for(uint32_t i=0;i<LAYERS;++i) {
        if(i<RECURRENT)assert(recurrent[i].attention_readout.mode==LIE_CUDA_QMM_PREFILL&&
            recurrent[i].ffn.readout.mode==LIE_CUDA_QMM_PREFILL&&recurrent[i].ffn.moe.mode==LIE_CUDA_QMM_PREFILL&&
            recurrent[i].ffn.grouped_writeback.mode==LIE_CUDA_QMM_PREFILL&&
            recurrent[i].attention_writeback.mode==LIE_CUDA_QMM_PREFILL&&
            recurrent[i].ffn.grouped_writeback.expert_output_f32==0u);
        else assert(attention[i].attention.mode==LIE_CUDA_QMM_PREFILL&&
            attention[i].attention_readout.mode==LIE_CUDA_QMM_PREFILL&&attention[i].ffn.moe.mode==LIE_CUDA_QMM_PREFILL&&
            attention[i].ffn.grouped_writeback.mode==LIE_CUDA_QMM_PREFILL&&
            attention[i].attention_writeback.mode==LIE_CUDA_QMM_PREFILL&&
            attention[i].ffn.grouped_writeback.expert_output_f32==0u);
    }
    const lie_cuda_qwen4exp_recurrent_layer_args phase_before=recurrent[0];
    const lie_cuda_qwen4exp_ple_args phase_ple_before=ple;
    assert(lie_cuda_qwen4exp_decoder_bind_state_mode(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,2u,NULL)==LIE_INVALID);
    assert(!memcmp(&phase_before,&recurrent[0],sizeof(phase_before))&&
        !memcmp(&phase_ple_before,&ple,sizeof(ple)));

    init_descriptors(layers,&ple,&stream_marker,0);
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_OK);
    assert(attention[LAYERS-1u].attention.prep.k_scales.data==NULL&&
        attention[LAYERS-1u].attention.attention.v_scales.data==NULL);

    init_descriptors(layers,&ple,&stream_marker,8);
    lie_cuda_span old_state_in=recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_IN];
    lie_cuda_span old_ple_tail=ple.ple.buffers[LIE_PLE_TAIL];
    state_layers[LAYERS-1u].pooled.bytes--;
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,42},layers,LAYERS,&ple,NULL)==LIE_INVALID);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_STATE_IN].data==old_state_in.data);
    assert(ple.ple.buffers[LIE_PLE_TAIL].data==old_ple_tail.data);
    state_layers[LAYERS-1u].pooled.bytes++;
    assert(lie_cuda_qwen4exp_decoder_bind_state(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},layers,LAYERS,&ple,NULL)==LIE_INVALID);

    /* Submit seals work; nonblocking poll commits only a successful window. */
    const lie_cuda_qwen_state_ticket ticket={&state,42};
    lie_error submit_error={0};
    init_descriptors(layers,&ple,&stream_marker,8);
    state.status=(lie_cuda_qwen_state_status){.position=1024,.rows=ROWS,
        .current=1,.generation=42,.phase=LIE_QWEN_STATE_ACTIVE};
    state.view.rows=ROWS;state.view.current=1;
    compute=(lie_cuda_qwen4exp_compute_args){
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,.struct_bytes=sizeof(compute),
        .model=&model,.weights=(const lie_cuda_qwen4exp_weights *)(uintptr_t)0x12345000u,
        .embedding={.abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
            .struct_bytes=sizeof(compute.embedding),
            .output=span((uintptr_t)0x60000000u,h_row*ROWS)},
        .decoder={.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
            .struct_bytes=sizeof(compute.decoder)},
        .head={.abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,
            .struct_bytes=sizeof(compute.head),
            .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
                .struct_bytes=sizeof(compute.head.mixer),.rows=1}},
        .completion_status=span((uintptr_t)0xa0000000u,4)};
    mock_enqueue_status=LIE_OK;mock_enqueue_calls=mock_seal_calls=0;
    mock_sealed_status=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_compute_submit(&compute,&state,ticket,layers,
        LAYERS,&ple,&submit_error)==LIE_OK);
    assert(mock_enqueue_calls==1&&mock_seal_calls==1&&
        mock_sealed_status.data==compute.completion_status.data&&
        state.status.phase==LIE_QWEN_STATE_SEALED&&!state.status.cancelled);
    uint32_t done=0,committed=0;
    mock_event_pending_polls=1;mock_commit_pending_polls=1;
    mock_async_commit=1;mock_accept_calls=mock_discard_calls=0;
    assert(lie_cuda_qwen4exp_compute_poll(&state,ticket,&done,&committed,
        &submit_error)==LIE_OK&&!done&&!committed);
    assert(lie_cuda_qwen4exp_compute_poll(&state,ticket,&done,&committed,
        &submit_error)==LIE_OK&&!done&&!committed);
    assert(state.status.phase==LIE_QWEN_STATE_COMMITTING&&mock_accept_calls==1);
    assert(lie_cuda_qwen4exp_compute_poll(&state,ticket,&done,&committed,
        &submit_error)==LIE_OK&&done&&committed);
    assert(state.status.phase==LIE_QWEN_STATE_IDLE&&state.status.position==1031u);

    state.status=(lie_cuda_qwen_state_status){.position=900,.rows=2,
        .current=0,.generation=44,.phase=LIE_QWEN_STATE_READY};
    const lie_cuda_qwen_state_ticket eager_ticket={&state,44};
    mock_async_commit=0;
    assert(lie_cuda_qwen4exp_compute_poll(&state,eager_ticket,&done,
        &committed,&submit_error)==LIE_OK&&done&&committed);
    assert(state.status.phase==LIE_QWEN_STATE_IDLE&&state.status.position==902u);

    init_descriptors(layers,&ple,&stream_marker,8);
    state.status=(lie_cuda_qwen_state_status){.position=1024,.rows=ROWS,
        .current=1,.generation=42,.phase=LIE_QWEN_STATE_ACTIVE};
    state.view.rows=ROWS;state.view.current=1;
    compute.embedding.ids=(lie_cuda_span){0};compute.embedding.rows=0;
    compute.decoder.rows=0;compute.head.mixer.rows=1;
    compute.embedding.output.bytes--;
    mock_enqueue_status=LIE_OK;mock_enqueue_calls=mock_seal_calls=0;
    mock_sealed_status=(lie_cuda_span){0};submit_error=(lie_error){0};
    assert(lie_cuda_qwen4exp_compute_submit(&compute,&state,ticket,layers,
        LAYERS,&ple,&submit_error)==LIE_INVALID);
    assert(mock_enqueue_calls==0&&mock_seal_calls==1&&!mock_sealed_status.data&&
        state.status.phase==LIE_QWEN_STATE_SEALED&&state.status.cancelled&&
        submit_error.message[0]);
    mock_async_commit=0;mock_event_pending_polls=0;
    assert(lie_cuda_qwen4exp_compute_poll(&state,ticket,&done,&committed,
        &submit_error)==LIE_CANCELLED&&done&&!committed);
    assert(state.status.phase==LIE_QWEN_STATE_IDLE&&mock_discard_calls==1);
    compute.embedding.output.bytes++;

    init_descriptors(layers,&ple,&stream_marker,8);
    state.status=(lie_cuda_qwen_state_status){.position=1024,.rows=ROWS,
        .current=1,.generation=42,.phase=LIE_QWEN_STATE_ACTIVE};
    state.view.rows=ROWS;state.view.current=1;
    compute.embedding.ids=(lie_cuda_span){0};compute.embedding.rows=0;
    compute.decoder.rows=0;compute.head.mixer.rows=1;
    mock_enqueue_status=LIE_BACKEND_FAILED;mock_enqueue_calls=mock_seal_calls=0;
    mock_sealed_status=(lie_cuda_span){0};submit_error=(lie_error){0};
    assert(lie_cuda_qwen4exp_compute_submit(&compute,&state,ticket,layers,
        LAYERS,&ple,&submit_error)==LIE_BACKEND_FAILED);
    assert(mock_enqueue_calls==1&&mock_seal_calls==1&&!mock_sealed_status.data&&
        state.status.phase==LIE_QWEN_STATE_SEALED&&state.status.cancelled&&
        !strcmp(submit_error.message,"mock enqueue failure"));
    assert(lie_cuda_qwen4exp_compute_poll(&state,ticket,&done,&committed,
        &submit_error)==LIE_CANCELLED&&done&&!committed);
    assert(state.status.phase==LIE_QWEN_STATE_IDLE&&mock_discard_calls==2);

    state.status=(lie_cuda_qwen_state_status){.position=1024,.rows=ROWS,
        .current=1,.generation=43,.phase=LIE_QWEN_STATE_READY,
        .numerical_status=0x80000000u};
    const lie_cuda_qwen_state_ticket numerical_ticket={&state,43};
    assert(lie_cuda_qwen4exp_compute_poll(&state,numerical_ticket,&done,
        &committed,&submit_error)==LIE_BACKEND_FAILED&&done&&!committed);
    assert(state.status.phase==LIE_QWEN_STATE_IDLE&&mock_discard_calls==3);
    return 0;
}
