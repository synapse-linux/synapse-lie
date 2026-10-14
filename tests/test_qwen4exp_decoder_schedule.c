/* SPDX-License-Identifier: MIT */
/* CPU contract fixture: tests only the decoder scheduler's order and preflight. */
#include "lie/cuda_qwen4exp_decoder.h"
#include "lie/cuda_hc.h"
#include "cuda_qwen4exp_layer_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

enum { LAYERS=LIE_QWEN4EXP_Q2_LAYERS, PLE_AT=17, ROWS=2 };
static lie_qwen4exp_config model_config;
static lie_qwen4exp_layer model_layers[LAYERS];
static lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];
static lie_cuda_attn_multi_binding qsa_bindings[LAYERS];
static lie_cuda_attn_multi_storage_binding qsa_storage_bindings[LAYERS];
/* The fixture runs multiple decoder cases before inspecting the trace. */
static int calls[LAYERS*2+8];
static size_t call_count;
static int ple_calls;
static unsigned cohort_ple_validate_calls,cohort_ple_enqueue_calls;
static unsigned refresh_count,fail_refresh;
static int pss_fresh;
static unsigned fused_count;
static int normalized_ready,fail_edge=-1;

lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *a,
    lie_error *e) {
    (void)e;
    assert(a&&a->abi_version==LIE_CUDA_HC_ABI&&a->struct_bytes==sizeof(*a));
    assert(a->rows==ROWS&&a->dims==2560u&&a->streams==4u&&a->mode==0u);
    assert(a->stream==(void *)(uintptr_t)0x4000);
    assert(a->h.data==(void *)(uintptr_t)0x8000&&a->hout.data==a->h.data);
    assert(a->pss.data==(void *)(uintptr_t)0x9000);
    assert(!a->branch.data&&!a->inject.data&&!a->y.data&&!a->weights.data);
    ++refresh_count;
    if(refresh_count==fail_refresh)return LIE_BACKEND_FAILED;
    pss_fresh=1;return LIE_OK;
}

static const lie_cuda_qwen4exp_hc_readout_args *readout_at(size_t i) {
    return model_layers[i].kind==LIE_QWEN4EXP_RECURRENT?
        &recurrent[i].attention_readout:&attention[i].attention_readout;
}
static const lie_cuda_qwen4exp_hc_grouped_args *writeback_at(size_t i) {
    return model_layers[i].kind==LIE_QWEN4EXP_RECURRENT?
        &recurrent[i].ffn.grouped_writeback:&attention[i].ffn.grouped_writeback;
}
lie_status lie_cuda_qwen4exp_hc_grouped_norm_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;
    for(size_t i=0;i+1u<LAYERS;++i)if(a==writeback_at(i)) {
        assert(i+1u!=PLE_AT&&r==readout_at(i+1u));
        return (int)i==fail_edge?LIE_INVALID:LIE_OK;
    }
    assert(0);return LIE_INVALID;
}

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m ? &model_config : NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,
                                                  uint32_t layer) {
    return m && layer<LAYERS ? &model_layers[layer] : NULL;
}

static lie_status fake_layer_validate(uint32_t rows,void *stream,lie_cuda_span h,
                                      lie_cuda_span pss,
                                      lie_cuda_qwen4exp_recurrent_layer_sizes *out,
                                      lie_error *e) {
    (void)e;
    if(rows!=ROWS||stream!=(void *)(uintptr_t)0x4000||h.data!=(void *)(uintptr_t)0x8000||
       pss.data!=(void *)(uintptr_t)0x9000)
        return LIE_INVALID;
    out->attention_readout.h_bytes=128;
    out->attention_readout.pss_bytes=32;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_recurrent_layer_validate(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,
    lie_cuda_qwen4exp_recurrent_layer_sizes *out,lie_error *e) {
    return a&&out?fake_layer_validate(a->attention_readout.rows,
        a->attention_readout.stream,a->attention_readout.h,a->attention_readout.pss,out,e):LIE_INVALID;
}
lie_status lie_cuda_qwen4exp_attention_layer_validate(
    const lie_cuda_qwen4exp_attention_layer_args *a,
    lie_cuda_qwen4exp_attention_layer_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_recurrent_layer_sizes z={0};
    lie_status s=a&&out?fake_layer_validate(a->attention_readout.rows,
        a->attention_readout.stream,a->attention_readout.h,a->attention_readout.pss,&z,e):LIE_INVALID;
    if(s==LIE_OK) {
        out->attention_readout.h_bytes=z.attention_readout.h_bytes;
        out->attention_readout.pss_bytes=z.attention_readout.pss_bytes;
    }
    return s;
}
static size_t recurrent_index(const lie_cuda_qwen4exp_recurrent_layer_args *a) {
    for(size_t i=0;i<LAYERS;++i)if(a==&recurrent[i])return i;
    return LAYERS;
}
static size_t attention_index(const lie_cuda_qwen4exp_attention_layer_args *a) {
    for(size_t i=0;i<LAYERS;++i)if(a==&attention[i])return i;
    return LAYERS;
}
static lie_status fake_continue(size_t i,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next) {
    assert(i<LAYERS&&pss_fresh&&normalized==(uint32_t)normalized_ready);
    const int expect_next=i+1u<LAYERS&&i+1u!=PLE_AT;
    assert((next!=NULL)==expect_next);
    if(next) {assert(next==readout_at(i+1u));++fused_count;}
    normalized_ready=next!=NULL;calls[call_count++]=(int)i;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    (void)e;return fake_continue(recurrent_index(a),normalized,next);
}
lie_status lie_cuda_qwen4exp_attention_layer_continue_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    (void)e;return fake_continue(attention_index(a),normalized,next);
}
lie_status lie_cuda_qwen4exp_ple_validate(const lie_cuda_qwen4exp_ple_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    (void)e;if(!a||!out||a->ple.rows!=ROWS||a->ple.stream!=(void *)(uintptr_t)0x4000)
        return LIE_INVALID;
    memset(out,0,sizeof(*out));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_enqueue(const lie_cuda_qwen4exp_ple_args *a,
                                           lie_error *e) {
    (void)e;assert(a);calls[call_count++]=-1;++ple_calls;pss_fresh=0;
    normalized_ready=0;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_cohort_validate(
    const lie_cuda_qwen4exp_ple_cohort_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    (void)e;assert(a&&out&&a->segment_count==1u);++cohort_ple_validate_calls;
    memset(out,0,sizeof(*out));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_cohort_enqueue(
    const lie_cuda_qwen4exp_ple_cohort_args *a,lie_error *e) {
    (void)e;assert(a&&a->segment_count==1u);++cohort_ple_enqueue_calls;
    calls[call_count++]=-1;++ple_calls;pss_fresh=0;normalized_ready=0;return LIE_OK;
}

static void init(void) {
    model_config=(lie_qwen4exp_config){.stored_layers=LAYERS+1u,
        .trunk_layers=LAYERS,.predictor_layers=1u,.ple_layer=PLE_AT};
    uint32_t qsa_ordinal=0;
    for(uint32_t i=0;i<LAYERS;++i) {
        model_layers[i].kind=(i%4u==1u)?LIE_QWEN4EXP_QSA_ATTENTION:LIE_QWEN4EXP_RECURRENT;
        if(model_layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            recurrent[i].attention_readout.rows=ROWS;
            recurrent[i].attention_readout.stream=(void *)(uintptr_t)0x4000;
            recurrent[i].attention_readout.h=(lie_cuda_span){(void *)(uintptr_t)0x8000,128};
            recurrent[i].attention_readout.pss=(lie_cuda_span){(void *)(uintptr_t)0x9000,32};
        } else {
            attention[i].attention_readout.rows=ROWS;
            attention[i].attention_readout.stream=(void *)(uintptr_t)0x4000;
            attention[i].attention_readout.h=(lie_cuda_span){(void *)(uintptr_t)0x8000,128};
            attention[i].attention_readout.pss=(lie_cuda_span){(void *)(uintptr_t)0x9000,32};
            qsa_bindings[i]=(lie_cuda_attn_multi_binding){
                .abi_version=LIE_CUDA_ATTN_MULTI_BINDING_ABI,
                .struct_bytes=sizeof(qsa_bindings[i]),.layer=qsa_ordinal++};
            qsa_storage_bindings[i]=(lie_cuda_attn_multi_storage_binding){
                .abi_version=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI,
                .struct_bytes=sizeof(qsa_storage_bindings[i]),
                .binding=&qsa_bindings[i]};
            attention[i].multi_storage=&qsa_storage_bindings[i];
        }
    }
}

int main(void) {
    init();
    lie_cuda_qwen4exp_decoder_layer layers[LAYERS]={0};
    for(uint32_t i=0;i<LAYERS;++i) {
        layers[i].abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI;
        layers[i].struct_bytes=sizeof(layers[i]);
        layers[i].kind=model_layers[i].kind;
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT)layers[i].operation.recurrent=&recurrent[i];
        else layers[i].operation.attention=&attention[i];
    }
    lie_cuda_qwen4exp_ple_args ple={0};
    ple.ple.rows=ROWS;ple.ple.stream=(void *)(uintptr_t)0x4000;
    ple.ple.buffers[LIE_PLE_H]=(lie_cuda_span){(void *)(uintptr_t)0x8000,128};
    ple.ple.buffers[LIE_PLE_OUT]=ple.ple.buffers[LIE_PLE_H];
    int fake_model;
    lie_cuda_qwen4exp_decoder_args args={
        .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,.struct_bytes=sizeof(args),
        .rows=ROWS,.layer_count=LAYERS,
        .model=(const lie_qwen4exp_gguf *)&fake_model,.layers=layers,.ple=&ple};
    lie_error error={0};lie_cuda_qwen4exp_decoder_sizes sizes;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_OK);
    assert(sizes.layer_count==LAYERS&&sizes.ple_layer==PLE_AT);
    model_config.stored_layers=LAYERS;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    model_config.stored_layers=LAYERS+1u;
    model_config.predictor_layers=0u;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    model_config.predictor_layers=1u;
    qsa_bindings[5].layer=0u;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    qsa_bindings[5].layer=1u;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_OK);

    assert(lie_cuda_qwen4exp_decoder_enqueue_before_ple(&args,&error)==LIE_OK);
    assert(call_count==PLE_AT&&ple_calls==0&&refresh_count==1u);
    assert(fused_count==PLE_AT-1u&&!normalized_ready);
    for(int i=0;i<PLE_AT;++i)assert(calls[i]==i);
    call_count=0;
    assert(lie_cuda_qwen4exp_decoder_enqueue_from_ple(&args,&error)==LIE_OK);
    assert(call_count==LAYERS-PLE_AT+1&&ple_calls==1&&refresh_count==2u);
    assert(fused_count==LAYERS-2u&&!normalized_ready);
    assert(calls[0]==-1);
    for(int i=PLE_AT;i<LAYERS;++i)assert(calls[1u+(unsigned)i-PLE_AT]==i);

    call_count=0;ple_calls=0;refresh_count=0;pss_fresh=0;fused_count=0;
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_OK);
    assert(call_count==LAYERS+1&&ple_calls==1&&refresh_count==2u);
    assert(fused_count==LAYERS-2u&&!normalized_ready);
    size_t at=0;
    for(int i=0;i<LAYERS;++i) {
        if(i==PLE_AT)assert(calls[at++]==-1);
        assert(calls[at++]==i);
    }
    lie_cuda_qwen4exp_ple_cohort_segment segment={.rows=ROWS,.keep=ROWS};
    lie_cuda_qwen4exp_ple_cohort_args cohort={
        .abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI,
        .struct_bytes=sizeof(cohort),.segment_count=1,.segments=&segment,
        .layer=ple};
    args.ple=&cohort.layer;args.ple_cohort=&cohort;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_OK);
    assert(cohort_ple_validate_calls==1u);
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_OK);
    assert(cohort_ple_enqueue_calls==1u);
    args.ple=&ple;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    args.ple_cohort=NULL;
    args.ple=&ple;
    /* A failed producer cannot submit a readout of stale PSS, either after
     * embedding or after PLE. No later layer is submitted on that stream. */
    call_count=0;ple_calls=0;refresh_count=0;pss_fresh=0;fail_refresh=1u;
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_BACKEND_FAILED);
    assert(!call_count&&!ple_calls&&!pss_fresh);
    call_count=0;refresh_count=0;fail_refresh=2u;
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_BACKEND_FAILED);
    assert(call_count==PLE_AT+1u&&ple_calls==1&&!pss_fresh);
    fail_refresh=0u;
    /* A malformed late fusion edge fails the complete preflight before even
     * the initial PSS producer. This is a host contract fixture, not a GPU run. */
    call_count=0;ple_calls=0;refresh_count=0;fail_edge=23;
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_INVALID);
    assert(!call_count&&!ple_calls&&!refresh_count);
    fail_edge=-1;
    layers[23].kind=layers[23].kind==LIE_QWEN4EXP_RECURRENT?
        LIE_QWEN4EXP_QSA_ATTENTION:LIE_QWEN4EXP_RECURRENT;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    layers[23].kind=model_layers[23].kind;
    recurrent[0].attention_readout.stream=(void *)(uintptr_t)0x5000;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    recurrent[0].attention_readout.stream=(void *)(uintptr_t)0x4000;
    attention[1].attention_readout.pss.data=(void *)(uintptr_t)0xA000;
    assert(lie_cuda_qwen4exp_decoder_validate(&args,&sizes,&error)==LIE_INVALID);
    return 0;
}
