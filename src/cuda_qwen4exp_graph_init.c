/* SPDX-License-Identifier: MIT */
/* Static descriptor bootstrap for TensorFold qwen4_exp/cuda/forward.py. */
#include "lie/cuda_qwen4exp_graph_init.h"
#include "lie/cuda_qwen4exp_state.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    HIDDEN=2560u,STREAMS=4u,LOW=320u,RECURRENT=36u,QSA=12u,
    STATUS_PREFIX=5u,STATUS_WORDS=LIE_CUDA_QWEN4EXP_GRAPH_STATUS_WORDS,
    STATUS_BYTES=STATUS_WORDS*sizeof(uint32_t),INV_FREQ_BYTES=32u*sizeof(float),
    TILE_CONTROL_BYTES=2u*sizeof(uint32_t),MAX_LAYER_ROWS=65535u/11u,
    ROPE_SECTION_H=11u,ROPE_SECTION_W=10u
};

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int mul_u64(uint64_t a,uint64_t b,uint64_t *out) {
    if(a&&b>UINT64_MAX/a)return 0;
    *out=a*b;return 1;
}
static int present(lie_cuda_span s,uint64_t bytes,uint32_t alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&!(p%alignment)&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static lie_cuda_span subspan(lie_cuda_span s,uint32_t word) {
    return (lie_cuda_span){(uint8_t *)s.data+(size_t)word*sizeof(uint32_t),sizeof(uint32_t)};
}
static lie_status profile_validate(const lie_qwen4exp_gguf *model,
    const lie_qwen4exp_config **config_out,lie_error *e) {
    const lie_qwen4exp_config *c=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!c||!config_out)return fail(e,LIE_INVALID,"Qwen4Exp graph bootstrap requires a validated model catalogue");
    if(c->hidden!=HIDDEN||!c->vocabulary||c->context_length!=262144u||
       c->stored_layers!=LIE_QWEN4EXP_Q2_LAYERS+1u||
       c->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||c->predictor_layers!=1u||
       c->full_attention_layers!=QSA||c->recurrent_layers!=RECURRENT||
       c->hc_streams!=STREAMS||c->hc_low_rank!=LOW||
       c->attention_heads!=24u||c->attention_kv_heads!=2u||
       c->attention_key_length!=256u||c->qsa_heads!=4u||
       c->qsa_key_length!=128u||c->qsa_top_k!=2048u||
       c->ple_dimension!=160u||c->ple_kernel!=4u||
       c->ple_ngram_size!=3u||c->ple_heads_per_ngram!=8u||
       c->ple_heads!=16u||c->ple_layer>=c->trunk_layers||
       c->rope_dimension!=64u||
       !isfinite(c->rms_epsilon)||fabs(c->rms_epsilon-1.0e-6)>1.0e-12||
       !isfinite(c->rope_freq_base)||fabs(c->rope_freq_base-1.0e7)>1.0e-3)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp graph geometry differs from the Antirez Q2 TensorFold profile");
    uint32_t recurrent=0,qsa=0;
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(model,i);
        if(!layer)return fail(e,LIE_INVALID,"Qwen4Exp graph catalogue is missing a decoder layer");
        if(layer->kind==LIE_QWEN4EXP_RECURRENT)++recurrent;
        else if(layer->kind==LIE_QWEN4EXP_QSA_ATTENTION)++qsa;
        else return fail(e,LIE_UNSUPPORTED,"Qwen4Exp graph catalogue has an unsupported decoder layer kind");
        if(i==c->ple_layer&&layer->kind!=LIE_QWEN4EXP_RECURRENT)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE must precede a recurrent decoder layer");
    }
    if(recurrent!=RECURRENT||qsa!=QSA)
        return fail(e,LIE_INVALID,"Qwen4Exp graph layer counts differ from the Antirez schedule");
    *config_out=c;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_init_plan(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_graph_init_options *o,
    lie_cuda_qwen4exp_graph_init_sizes *out,lie_error *e) {
    const lie_qwen4exp_config *c=NULL;lie_status s=profile_validate(model,&c,e);
    if(s!=LIE_OK)return s;
    if(!o||!out||o->abi_version!=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI||
       o->struct_bytes!=sizeof(*o)||!o->rows||o->rows>MAX_LAYER_ROWS||
       !o->head_rows||o->head_rows>o->rows||
       (o->kv_bits!=0u&&o->kv_bits!=4u&&o->kv_bits!=8u)||
       o->qsa_tile_rows>256u||o->qsa_tile_rows>o->rows||
       o->output_f32>1u||o->reserved||
       o->gdn_launch.abi_version!=LIE_CUDA_GDN_ABI||
       o->gdn_launch.struct_bytes!=sizeof(o->gdn_launch)||
       !o->gdn_launch.sms||o->gdn_launch.device<0)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp graph rows, KV mode, device launch or descriptor ABI");
    lie_cuda_qwen4exp_graph_init_sizes z={0};
    uint64_t wide,pss_elements,logit_elements,ple_rows;
    if(!mul_u64(c->hidden,c->hc_streams,&wide)||
       !mul_u64(o->rows,wide,&z.h_bytes)||!mul_u64(z.h_bytes,2u,&z.h_bytes)||
       !mul_u64(o->rows,(c->hidden/256u)*c->hc_streams,&pss_elements)||
       !mul_u64(pss_elements,sizeof(float),&z.pss_bytes)||
       !mul_u64(o->head_rows,c->vocabulary,&logit_elements)||
       !mul_u64(logit_elements,o->output_f32?sizeof(float):sizeof(uint16_t),&z.logits_bytes)||
       !mul_u64(o->rows,c->ple_heads,&ple_rows)||
       !mul_u64(ple_rows,c->ple_dimension,&ple_rows)||
       !mul_u64(ple_rows,sizeof(uint16_t),&z.ple_words_host_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp graph row storage extent overflows");
    z.inverse_frequency_bytes=INV_FREQ_BYTES;
    z.tile_control_bytes=o->qsa_tile_rows?TILE_CONTROL_BYTES:0u;
    z.status_words_bytes=STATUS_BYTES;
    *out=z;return LIE_OK;
}

static void init_readout(lie_cuda_qwen4exp_hc_readout_args *a,uint32_t rows,
    uint32_t has_inject,float epsilon,void *stream,lie_cuda_span h,lie_cuda_span pss) {
    *a=(lie_cuda_qwen4exp_hc_readout_args){
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,.struct_bytes=sizeof(*a),
        .rows=rows,.mode=rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,.has_inject=has_inject,.epsilon=epsilon,.stream=stream,.h=h,.pss=pss};
}
static void init_ffn(lie_cuda_qwen4exp_ffn_args *a,uint32_t rows,float epsilon,
    void *stream,lie_cuda_span h,lie_cuda_span pss,lie_cuda_span moe_status) {
    memset(a,0,sizeof(*a));
    a->abi_version=LIE_CUDA_QWEN4EXP_FFN_ABI;a->struct_bytes=sizeof(*a);
    init_readout(&a->readout,rows,1u,epsilon,stream,h,pss);
    a->moe.abi_version=LIE_CUDA_QWEN4EXP_MOE_ABI;
    a->moe.struct_bytes=sizeof(a->moe);a->moe.rows=rows;
    a->moe.mode=rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL;
    a->moe.input_stride=HIDDEN;
    /* TensorFold's routed and shared branches apply unbounded SiLU(gate)*up. */
    a->moe.swiglu_limit=0.f;a->moe.stream=stream;a->moe.status=moe_status;
    a->grouped_writeback.abi_version=LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI;
    a->grouped_writeback.struct_bytes=sizeof(a->grouped_writeback);
    a->grouped_writeback.rows=rows;a->grouped_writeback.stream=stream;
    a->grouped_writeback.expert_output_f32=rows==1u;
    a->grouped_writeback.mode=a->moe.mode;
    a->grouped_writeback.h=h;a->grouped_writeback.hout=h;
    a->grouped_writeback.pss=pss;
}
static void init_recurrent(lie_cuda_qwen4exp_recurrent_layer_args *a,
    uint32_t rows,float epsilon,void *stream,const lie_cuda_gdn_launch *launch,
    lie_cuda_span h,lie_cuda_span pss,lie_cuda_span gdn_status,
    lie_cuda_span moe_status) {
    memset(a,0,sizeof(*a));
    a->abi_version=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI;
    a->struct_bytes=sizeof(*a);
    init_readout(&a->attention_readout,rows,1u,epsilon,stream,h,pss);
    a->recurrent=(lie_cuda_qwen4exp_gdn_args){
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_ABI,
        .struct_bytes=sizeof(a->recurrent),.rows=rows,.input_stride=HIDDEN,
        .stream=stream,.status=gdn_status,
        .gdn={.abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(lie_cuda_gdn_args),
            .mode=rows==1u?LIE_GDN_DECODE:LIE_GDN_PREFILL,.rows=rows,.nk=16u,.nv=48u,.epsilon=epsilon,
            .launch=*launch,.stream=stream}};
    a->attention_writeback=(lie_cuda_qwen4exp_hc_branch_args){
        .abi_version=LIE_CUDA_QWEN4EXP_HC_BRANCH_ABI,
        .struct_bytes=sizeof(a->attention_writeback),.rows=rows,.stream=stream,
        .mode=a->attention_readout.mode,
        .h=h,.hout=h,.pss=pss};
    init_ffn(&a->ffn,rows,epsilon,stream,h,pss,moe_status);
}
static void init_attention(lie_cuda_qwen4exp_attention_layer_args *a,
    uint32_t rows,uint32_t kv_bits,uint32_t tile_rows,float epsilon,void *stream,
    lie_cuda_span h,lie_cuda_span pss,lie_cuda_span inv_freq,
    lie_cuda_span tile_control,lie_cuda_span gate_status,lie_cuda_span moe_status) {
    memset(a,0,sizeof(*a));
    a->abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI;
    a->struct_bytes=sizeof(*a);
    init_readout(&a->attention_readout,rows,1u,epsilon,stream,h,pss);
    a->attention=(lie_cuda_qwen4exp_attention_args){
        .abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_ABI,
        .struct_bytes=sizeof(a->attention),.rows=rows,.input_stride=HIDDEN,.mode=rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,
        .tile_rows=tile_rows,.stream=stream,.tile_control=tile_control,
        .prep={.abi_version=LIE_CUDA_ATTN_PREP_ABI,
            .struct_bytes=sizeof(a->attention.prep),.rows=rows,.capacity=rows,
            .context=rows,.bits=kv_bits,.rope_mode=LIE_QSA_ROPE_TEXT,
            .section_h=ROPE_SECTION_H,.section_w=ROPE_SECTION_W,
            .epsilon=epsilon,.stream=stream,.inv_freq=inv_freq},
        .index={.abi_version=LIE_CUDA_QSA_SCORE_ABI,
            .struct_bytes=sizeof(a->attention.index),.rows=tile_rows?tile_rows:rows,
            .capacity=rows,.context=rows,.budget=2048u,
            .rope_mode=LIE_QSA_ROPE_TEXT,.section_h=ROPE_SECTION_H,
            .section_w=ROPE_SECTION_W,.epsilon=epsilon,.stream=stream,
            .inv_freq=inv_freq},
        .selection={.abi_version=LIE_CUDA_QSA_ABI,
            .struct_bytes=sizeof(a->attention.selection),.rows=tile_rows?tile_rows:rows,
            .capacity=rows,.context=rows,.budget=2048u,.ratio=4u,.stream=stream},
        .attention={.abi_version=LIE_CUDA_ATTENTION_ABI,
            .struct_bytes=sizeof(a->attention.attention),.rows=tile_rows?tile_rows:rows,
            .capacity=rows,.context=rows,.bits=kv_bits,.stream=stream},
        .gate={.abi_version=LIE_CUDA_ATTN_GATE_ABI,
            .struct_bytes=sizeof(a->attention.gate),.rows=rows,.stream=stream,
            .status=gate_status}};
    a->attention_writeback=(lie_cuda_qwen4exp_hc_branch_args){
        .abi_version=LIE_CUDA_QWEN4EXP_HC_BRANCH_ABI,
        .struct_bytes=sizeof(a->attention_writeback),.rows=rows,.stream=stream,
        .mode=a->attention_readout.mode,
        .h=h,.hout=h,.pss=pss};
    init_ffn(&a->ffn,rows,epsilon,stream,h,pss,moe_status);
}

lie_status lie_cuda_qwen4exp_graph_init(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_weights *weights,
    const lie_cuda_qwen4exp_graph_init_options *o,
    lie_cuda_qwen4exp_decoder_layer *layers,
    lie_cuda_qwen4exp_recurrent_layer_args recurrent[LIE_QWEN4EXP_Q2_LAYERS],
    lie_cuda_qwen4exp_attention_layer_args attention[LIE_QWEN4EXP_Q2_LAYERS],
    lie_cuda_qwen4exp_ple_args *ple,lie_cuda_qwen4exp_compute_args *compute,
    lie_error *e) {
    if(!weights||!layers||!recurrent||!attention||!ple||!compute||!o||!o->stream)
        return fail(e,LIE_INVALID,"Qwen4Exp graph bootstrap is missing a descriptor owner");
    lie_cuda_qwen4exp_graph_init_sizes z;
    lie_status s=lie_cuda_qwen4exp_graph_init_plan(model,o,&z,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    if(!present(o->h,z.h_bytes,16u)||!present(o->pss,z.pss_bytes,16u)||
       !present(o->logits,z.logits_bytes,16u)||
       !present(o->ple_words_host,z.ple_words_host_bytes,2u)||
       !present(o->inverse_frequency,z.inverse_frequency_bytes,4u)||
       !present(o->status_words,z.status_words_bytes,4u)||
       (o->qsa_tile_rows?!present(o->tile_control,z.tile_control_bytes,4u):
          (o->tile_control.data||o->tile_control.bytes)))
        return fail(e,LIE_INVALID,"Qwen4Exp graph storage does not cover its planned persistent buffers");
    const lie_cuda_span spans[]={o->h,o->pss,o->logits,o->ple_words_host,
        o->inverse_frequency,o->tile_control,o->status_words};
    const uint64_t bytes[]={z.h_bytes,z.pss_bytes,z.logits_bytes,
        z.ple_words_host_bytes,z.inverse_frequency_bytes,z.tile_control_bytes,
        z.status_words_bytes};
    for(uint32_t i=0;i<sizeof(spans)/sizeof(spans[0]);++i)
        for(uint32_t j=0;j<i;++j)
            if(overlaps(spans[i],bytes[i],spans[j],bytes[j]))
                return fail(e,LIE_INVALID,"Qwen4Exp graph persistent buffers overlap");

    const float epsilon=(float)c->rms_epsilon;
    memset(layers,0,sizeof(*layers)*LIE_QWEN4EXP_Q2_LAYERS);
    memset(recurrent,0,sizeof(*recurrent)*LIE_QWEN4EXP_Q2_LAYERS);
    memset(attention,0,sizeof(*attention)*LIE_QWEN4EXP_Q2_LAYERS);
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,i);
        const uint32_t status_index=STATUS_PREFIX+2u*i;
        const lie_cuda_span moe_status=subspan(o->status_words,status_index+1u);
        if(fact->kind==LIE_QWEN4EXP_RECURRENT) {
            const lie_cuda_span gdn_status=subspan(o->status_words,status_index);
            init_recurrent(&recurrent[i],o->rows,epsilon,o->stream,&o->gdn_launch,
                o->h,o->pss,gdn_status,moe_status);
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=fact->kind,
                .operation.recurrent=&recurrent[i]};
        } else {
            const lie_cuda_span gate_status=subspan(o->status_words,status_index);
            init_attention(&attention[i],o->rows,o->kv_bits,o->qsa_tile_rows,
                epsilon,o->stream,o->h,o->pss,o->inverse_frequency,
                o->tile_control,gate_status,moe_status);
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=fact->kind,
                .operation.attention=&attention[i]};
        }
    }
    memset(ple,0,sizeof(*ple));
    ple->abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI;ple->struct_bytes=sizeof(*ple);
    ple->keep=o->rows;ple->key_weight=(lie_cuda_qwen4exp_tensor_view){0};
    ple->value_weight=(lie_cuda_qwen4exp_tensor_view){0};
    ple->ple=(lie_cuda_ple_args){
        .abi_version=LIE_CUDA_PLE_ABI,.struct_bytes=sizeof(ple->ple),
        .rows=o->rows,.dims=c->hidden,.streams=c->hc_streams,
        .heads=c->ple_heads,.head_dim=c->ple_dimension,.taps=c->ple_kernel,
        .dilation=3u,.mode=o->rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,.table_bits=16u,.epsilon=epsilon,
        .embedding_scale=1.f,.stream=o->stream};
    ple->ple.buffers[LIE_PLE_H]=o->h;ple->ple.buffers[LIE_PLE_OUT]=o->h;
    ple->ple.buffers[LIE_PLE_UPSTREAM_STATUS]=subspan(o->status_words,0u);
    ple->ple.buffers[LIE_PLE_EMBED_STATUS]=subspan(o->status_words,2u);
    ple->ple.buffers[LIE_PLE_GATE_STATUS]=subspan(o->status_words,3u);
    ple->ple.buffers[LIE_PLE_STATUS]=subspan(o->status_words,4u);

    memset(compute,0,sizeof(*compute));
    compute->abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI;
    compute->struct_bytes=sizeof(*compute);compute->model=model;
    compute->weights=weights;
    compute->embedding=(lie_cuda_qwen4exp_embedding_args){
        .abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
        .struct_bytes=sizeof(compute->embedding),.rows=o->rows,
        .vocabulary=c->vocabulary,.hidden=c->hidden,.copies=c->hc_streams,
        .stream=o->stream,.output=o->h,
        .status=subspan(o->status_words,0u)};
    compute->decoder=(lie_cuda_qwen4exp_decoder_args){
        .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
        .struct_bytes=sizeof(compute->decoder),.rows=o->rows,
        .layer_count=LIE_QWEN4EXP_Q2_LAYERS,.mode=o->rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,.model=model,.layers=layers,.ple=ple};
    compute->head=(lie_cuda_qwen4exp_head_args){
        .abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,
        .struct_bytes=sizeof(compute->head),.output_f32=o->output_f32,
        .model=model,.weights=weights,
        .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
            .struct_bytes=sizeof(compute->head.mixer),.rows=o->head_rows,
            .mode=o->rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,.has_inject=0u,.epsilon=epsilon,.stream=o->stream,.h=o->h,.pss=o->pss},
        .logits=o->logits};
    compute->ple_words_host=o->ple_words_host;
    compute->completion_status=subspan(o->status_words,1u);
    return LIE_OK;
}
