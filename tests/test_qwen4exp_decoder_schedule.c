/* SPDX-License-Identifier: MIT */
/* CPU contract fixture: tests only the decoder scheduler's order and preflight. */
#include "lie/cuda_qwen4exp_decoder.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

enum { LAYERS=LIE_QWEN4EXP_Q2_LAYERS, PLE_AT=17, ROWS=2 };
static lie_qwen4exp_config model_config;
static lie_qwen4exp_layer model_layers[LAYERS];
static lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];
static int calls[LAYERS+1];
static size_t call_count;
static int ple_calls;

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
lie_status lie_cuda_qwen4exp_recurrent_layer_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *a,lie_error *e) {
    (void)e;size_t i=recurrent_index(a);assert(i<LAYERS);calls[call_count++]=(int)i;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_layer_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *a,lie_error *e) {
    (void)e;size_t i=attention_index(a);assert(i<LAYERS);calls[call_count++]=(int)i;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_validate(const lie_cuda_qwen4exp_ple_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    (void)e;if(!a||!out||a->ple.rows!=ROWS||a->ple.stream!=(void *)(uintptr_t)0x4000)
        return LIE_INVALID;
    memset(out,0,sizeof(*out));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ple_enqueue(const lie_cuda_qwen4exp_ple_args *a,
                                           lie_error *e) {
    (void)e;assert(a);calls[call_count++]=-1;++ple_calls;return LIE_OK;
}

static void init(void) {
    model_config=(lie_qwen4exp_config){.stored_layers=LAYERS+1u,
        .trunk_layers=LAYERS,.predictor_layers=1u,.ple_layer=PLE_AT};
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

    assert(lie_cuda_qwen4exp_decoder_enqueue_before_ple(&args,&error)==LIE_OK);
    assert(call_count==PLE_AT&&ple_calls==0);
    for(int i=0;i<PLE_AT;++i)assert(calls[i]==i);
    call_count=0;
    assert(lie_cuda_qwen4exp_decoder_enqueue_from_ple(&args,&error)==LIE_OK);
    assert(call_count==LAYERS-PLE_AT+1&&ple_calls==1);
    assert(calls[0]==-1);
    for(int i=PLE_AT;i<LAYERS;++i)assert(calls[1u+i-PLE_AT]==i);

    call_count=0;ple_calls=0;
    assert(lie_cuda_qwen4exp_decoder_enqueue(&args,&error)==LIE_OK);
    assert(call_count==LAYERS+1&&ple_calls==1);
    size_t at=0;
    for(int i=0;i<LAYERS;++i) {
        if(i==PLE_AT)assert(calls[at++]==-1);
        assert(calls[at++]==i);
    }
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
