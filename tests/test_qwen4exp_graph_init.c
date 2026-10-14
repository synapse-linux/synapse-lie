/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_graph_init.h"
#include "../src/qwen4exp_descriptor_snapshot.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { LAYERS=LIE_QWEN4EXP_Q2_LAYERS,ROWS=8,VOCAB=32000,
       STATUS_WORDS=LIE_CUDA_QWEN4EXP_GRAPH_STATUS_WORDS };
struct lie_qwen4exp_gguf { uint32_t marker; };
static lie_qwen4exp_config config;
static lie_qwen4exp_layer model_layers[LAYERS];

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m?&config:NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {
    return m&&i<LAYERS?&model_layers[i]:NULL;
}

static void *buffer(uint64_t bytes) {
    size_t n=(size_t)((bytes+255u)&~UINT64_C(255));
    void *p=aligned_alloc(256u,n?n:256u);assert(p);memset(p,0,n?n:256u);return p;
}
static lie_cuda_span span(void *p,uint64_t n) { return (lie_cuda_span){p,n}; }

int main(void) {
    config=(lie_qwen4exp_config){.hidden=2560,.vocabulary=VOCAB,
        .context_length=262144,.stored_layers=49,.trunk_layers=48,
        .predictor_layers=1,.experts=512,.experts_used=10,
        .down_logical_width=640,.down_physical_width=768,.hc_streams=4,
        .hc_low_rank=320,.attention_heads=24,.attention_kv_heads=2,
        .attention_key_length=256,.attention_value_length=256,.rope_dimension=64,
        .ssm_conv_kernel=4,.ssm_state_size=128,.ssm_group_count=16,
        .ssm_time_step_rank=48,.ssm_inner_size=6144,.qsa_heads=4,
        .qsa_key_length=128,.qsa_top_k=2048,.full_attention_layers=12,
        .recurrent_layers=36,.rms_epsilon=1.0e-6,.rope_freq_base=1.0e7,
        .ple_layer=17,.ple_dimension=160,.ple_kernel=4,.ple_ngram_size=3,
        .ple_heads_per_ngram=8,.ple_heads=16};
    uint32_t rec=0,qsa=0;
    for(uint32_t i=0;i<LAYERS;++i) {
        model_layers[i].kind=i%4u==3u?LIE_QWEN4EXP_QSA_ATTENTION:LIE_QWEN4EXP_RECURRENT;
        rec+=model_layers[i].kind==LIE_QWEN4EXP_RECURRENT;
        qsa+=model_layers[i].kind==LIE_QWEN4EXP_QSA_ATTENTION;
    }
    assert(rec==36&&qsa==12&&model_layers[config.ple_layer].kind==LIE_QWEN4EXP_RECURRENT);

    int stream=1,weights_marker=1;
    lie_qwen4exp_gguf model={.marker=1};
    const uint64_t h_bytes=(uint64_t)ROWS*2560u*4u*2u;
    const uint64_t pss_bytes=(uint64_t)ROWS*10u*4u*sizeof(float);
    const uint64_t logits_bytes=(uint64_t)VOCAB*sizeof(uint16_t);
    const uint64_t ple_bytes=(uint64_t)ROWS*16u*160u*sizeof(uint16_t);
    const uint64_t status_bytes=(uint64_t)STATUS_WORDS*sizeof(uint32_t);
    lie_cuda_qwen4exp_graph_init_options o={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
        .struct_bytes=sizeof(o),.rows=ROWS,.head_rows=1,.kv_bits=8,
        .qsa_tile_rows=ROWS,.stream=&stream,
        .gdn_launch={.abi_version=LIE_CUDA_GDN_ABI,
            .struct_bytes=sizeof(lie_cuda_gdn_launch),.sms=100,.device=0},
        .h=span(buffer(h_bytes),h_bytes),.pss=span(buffer(pss_bytes),pss_bytes),
        .logits=span(buffer(logits_bytes),logits_bytes),
        .ple_words_host=span(buffer(ple_bytes),ple_bytes),
        .inverse_frequency=span(buffer(128),128),
        .tile_control=span(buffer(8),8),
        .status_words=span(buffer(status_bytes),status_bytes)};
    lie_cuda_qwen4exp_graph_init_sizes z;lie_error error={0};
    assert(lie_cuda_qwen4exp_graph_init_plan(&model,&o,&z,&error)==LIE_OK);
    assert(z.h_bytes==h_bytes&&z.pss_bytes==pss_bytes&&
        z.logits_bytes==logits_bytes&&z.ple_words_host_bytes==ple_bytes&&
        z.status_words_bytes==status_bytes&&z.inverse_frequency_bytes==128&&
        z.tile_control_bytes==8);
    /* Multi-slot decode keeps joined H/PSS rows while staging one vocabulary
     * output per request, smaller than the maximum graph row capacity. */
    o.head_rows=4u;
    assert(lie_cuda_qwen4exp_graph_init_plan(&model,&o,&z,&error)==LIE_OK);
    assert(z.h_bytes==h_bytes&&z.pss_bytes==pss_bytes&&
        z.logits_bytes==(uint64_t)4u*VOCAB*sizeof(uint16_t));
    o.head_rows=ROWS+1u;
    assert(lie_cuda_qwen4exp_graph_init_plan(&model,&o,&z,&error)==LIE_INVALID);
    o.head_rows=1u;

    lie_cuda_qwen4exp_decoder_layer layers[LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
    lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];
    lie_cuda_qwen4exp_ple_args ple;
    lie_cuda_qwen4exp_compute_args compute;
    assert(lie_cuda_qwen4exp_graph_init(&model,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,&o,layers,recurrent,
        attention,&ple,&compute,&error)==LIE_OK);
    /* Snapshot immutable descriptors, then simulate destructive per-window
     * State/workspace/cohort binding. Restore must preserve encoded loans and
     * reset all transient fields without retaining pointers into the snapshot. */
    {
    lie_qwen4exp_descriptor_snapshot *saved=calloc(1,sizeof(*saved));
    assert(saved);
    lie_qwen4exp_descriptor_copy(saved->layers,saved->recurrent,saved->attention,
        &saved->ple,&saved->compute,layers,recurrent,attention,&ple,&compute);
    assert(saved->compute.decoder.layers==saved->layers);
    assert(saved->compute.decoder.ple==&saved->ple);
    for(unsigned pass=0;pass<2;++pass) {
        memset(layers,0xa5,sizeof(layers));memset(recurrent,0xa5,sizeof(recurrent));
        memset(attention,0xa5,sizeof(attention));memset(&ple,0xa5,sizeof(ple));
        memset(&compute,0xa5,sizeof(compute));
        lie_qwen4exp_descriptor_copy(layers,recurrent,attention,&ple,&compute,
            saved->layers,saved->recurrent,saved->attention,&saved->ple,&saved->compute);
        assert(compute.decoder.layers==layers&&compute.decoder.ple==&ple);
        assert(!memcmp(recurrent,saved->recurrent,sizeof(recurrent)));
        assert(!memcmp(attention,saved->attention,sizeof(attention)));
        assert(!memcmp(&ple,&saved->ple,sizeof(ple)));
        for(uint32_t i=0;i<LAYERS;++i) {
            if(layers[i].kind==LIE_QWEN4EXP_RECURRENT)
                assert(layers[i].operation.recurrent==&recurrent[i]);
            else assert(layers[i].operation.attention==&attention[i]);
        }
    }
    for(uint32_t slots=2u;slots<=8u;slots*=2u) {
        lie_cuda_qwen4exp_graph_init_options co=lie_qwen4exp_cohort_graph_options(&o,slots);
        void *extra=buffer((uint64_t)slots*VOCAB*2u);
        co.logits=span(extra,(uint64_t)slots*VOCAB*2u);
        assert(lie_cuda_qwen4exp_graph_init(&model,
            (const lie_cuda_qwen4exp_weights *)&weights_marker,&co,layers,recurrent,
            attention,&ple,&compute,&error)==LIE_OK);
        for(uint32_t i=0;i<LAYERS;++i)if(layers[i].kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            assert(!attention[i].attention.tile_rows&&!attention[i].attention.tile_control.data);
            assert(attention[i].attention.index.rows==slots&&attention[i].attention.attention.rows==slots);
            assert(saved->attention[i].attention.tile_rows==ROWS);
        }
        assert(compute.decoder.rows==slots&&compute.head.mixer.rows==slots);
        free(extra);
    }
    lie_qwen4exp_descriptor_copy(layers,recurrent,attention,&ple,&compute,
        saved->layers,saved->recurrent,saved->attention,&saved->ple,&saved->compute);
    free(saved);
    }
    assert(compute.model==&model&&compute.weights==(void *)&weights_marker);
    assert(compute.decoder.layer_count==LAYERS&&compute.decoder.rows==ROWS);
    assert(compute.embedding.output.data==o.h.data&&compute.head.logits.data==o.logits.data);
    assert(compute.head.mixer.rows==1&&compute.head.mixer.has_inject==0);
    assert(ple.ple.table_bits==16&&ple.ple.heads==16&&ple.ple.head_dim==160&&
        ple.ple.stream==&stream&&ple.ple.buffers[LIE_PLE_H].data==o.h.data&&
        ple.ple.buffers[LIE_PLE_OUT].data==o.h.data&&
        !ple.ple.buffers[LIE_PLE_PSS].data);
    assert(ple.ple.buffers[LIE_PLE_STATUS].data==
        (uint8_t *)o.status_words.data+4u*sizeof(uint32_t));

    uint32_t seen_rec=0,seen_qsa=0;
    for(uint32_t i=0;i<LAYERS;++i) {
        assert(layers[i].kind==model_layers[i].kind);
        if(layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            ++seen_rec;
            assert(layers[i].operation.recurrent==&recurrent[i]);
            assert(recurrent[i].recurrent.status.data==
                (uint8_t *)o.status_words.data+(5u+2u*i)*sizeof(uint32_t));
            assert(recurrent[i].ffn.moe.status.data==
                (uint8_t *)o.status_words.data+(6u+2u*i)*sizeof(uint32_t));
            assert(recurrent[i].ffn.moe.swiglu_limit==0.f);
        } else {
            ++seen_qsa;
            assert(layers[i].operation.attention==&attention[i]);
            assert(attention[i].attention.prep.bits==8&&
                attention[i].attention.prep.inv_freq.data==o.inverse_frequency.data);
            assert(attention[i].attention.gate.status.data==
                (uint8_t *)o.status_words.data+(5u+2u*i)*sizeof(uint32_t));
            assert(attention[i].ffn.moe.status.data==
                (uint8_t *)o.status_words.data+(6u+2u*i)*sizeof(uint32_t));
            assert(attention[i].attention.tile_control.data==o.tile_control.data);
        }
    }
    assert(seen_rec==36&&seen_qsa==12);

    /* Storage planning is independent of a live execution queue, but graph
     * construction must retain the concrete shared stream. */
    o.stream=NULL;
    assert(lie_cuda_qwen4exp_graph_init_plan(&model,&o,&z,&error)==LIE_OK);
    const lie_cuda_qwen4exp_compute_args before_no_stream=compute;
    assert(lie_cuda_qwen4exp_graph_init(&model,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,&o,layers,recurrent,
        attention,&ple,&compute,&error)==LIE_INVALID);
    assert(memcmp(&compute,&before_no_stream,sizeof(compute))==0);
    o.stream=&stream;

    /* Invalid storage must be refused before caller descriptors are changed. */
    const lie_cuda_qwen4exp_compute_args previous=compute;
    lie_cuda_span saved=o.pss;o.pss=o.h;
    assert(lie_cuda_qwen4exp_graph_init(&model,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,&o,layers,recurrent,
        attention,&ple,&compute,&error)==LIE_INVALID);
    assert(memcmp(&compute,&previous,sizeof(compute))==0);
    o.pss=saved;o.kv_bits=3;
    assert(lie_cuda_qwen4exp_graph_init_plan(&model,&o,&z,&error)==LIE_INVALID);

    free(o.h.data);free(o.pss.data);free(o.logits.data);free(o.ple_words_host.data);
    free(o.inverse_frequency.data);free(o.tile_control.data);free(o.status_words.data);
    return 0;
}
