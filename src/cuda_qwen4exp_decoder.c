/* SPDX-License-Identifier: MIT */
/* TensorFold qwen4_exp/cuda/forward.py::layer_forward over its AR schedule. */
#include "lie/cuda_qwen4exp_decoder.h"
#include "lie/cuda_hc.h"
#include "cuda_qwen4exp_layer_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}

static const lie_cuda_qwen4exp_hc_readout_args *attention_readout(
    const lie_cuda_qwen4exp_decoder_layer *layer) {
    return layer->kind==LIE_QWEN4EXP_RECURRENT?
        &layer->operation.recurrent->attention_readout:
        &layer->operation.attention->attention_readout;
}
static const lie_cuda_qwen4exp_hc_grouped_args *grouped_writeback(
    const lie_cuda_qwen4exp_decoder_layer *layer) {
    return layer->kind==LIE_QWEN4EXP_RECURRENT?
        &layer->operation.recurrent->ffn.grouped_writeback:
        &layer->operation.attention->ffn.grouped_writeback;
}

static lie_status layer_validate(const lie_cuda_qwen4exp_decoder_layer *layer,
    uint32_t expected,uint32_t rows,uint32_t *kind,void **stream,
    lie_cuda_span *h,uint64_t *h_bytes,lie_cuda_span *pss,
    uint64_t *pss_bytes,lie_error *e) {
    if(!layer||layer->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       layer->struct_bytes!=sizeof(*layer)||layer->kind!=expected)
        return invalid(e,"Qwen4Exp decoder layer descriptor differs from the model schedule");
    if(expected==LIE_QWEN4EXP_RECURRENT) {
        const lie_cuda_qwen4exp_recurrent_layer_args *a=layer->operation.recurrent;
        lie_cuda_qwen4exp_recurrent_layer_sizes z;
        lie_status s=lie_cuda_qwen4exp_recurrent_layer_validate(a,&z,e);
        if(s!=LIE_OK)return s;
        if(a->attention_readout.rows!=rows)
            return invalid(e,"Qwen4Exp recurrent layer row count differs from decoder window");
        *kind=expected;*stream=a->attention_readout.stream;
        *h=a->attention_readout.h;*h_bytes=z.attention_readout.h_bytes;
        *pss=a->attention_readout.pss;*pss_bytes=z.attention_readout.pss_bytes;
        return LIE_OK;
    }
    if(expected==LIE_QWEN4EXP_QSA_ATTENTION) {
        const lie_cuda_qwen4exp_attention_layer_args *a=layer->operation.attention;
        lie_cuda_qwen4exp_attention_layer_sizes z;
        lie_status s=lie_cuda_qwen4exp_attention_layer_validate(a,&z,e);
        if(s!=LIE_OK)return s;
        if(a->attention_readout.rows!=rows)
            return invalid(e,"Qwen4Exp QSA layer row count differs from decoder window");
        *kind=expected;*stream=a->attention_readout.stream;
        *h=a->attention_readout.h;*h_bytes=z.attention_readout.h_bytes;
        *pss=a->attention_readout.pss;*pss_bytes=z.attention_readout.pss_bytes;
        return LIE_OK;
    }
    return invalid(e,"Unsupported Qwen4Exp decoder layer kind");
}

lie_status lie_cuda_qwen4exp_decoder_validate(
    const lie_cuda_qwen4exp_decoder_args *a,
    lie_cuda_qwen4exp_decoder_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       a->struct_bytes!=sizeof(*a)||!a->model||!a->layers||!a->rows||
       a->layer_count!=LIE_QWEN4EXP_Q2_LAYERS||a->mode>LIE_CUDA_QMM_PREFILL)
        return invalid(e,"Invalid Qwen4Exp 48-layer decoder descriptor");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(a->model);
    if(!config||config->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       config->predictor_layers!=1u||
       config->stored_layers!=LIE_QWEN4EXP_Q2_LAYERS+1u||
       config->ple_layer>=config->trunk_layers||!a->ple||
       (a->ple_cohort&&a->ple!=&a->ple_cohort->layer))
        return invalid(e,"Qwen4Exp decoder requires its validated 48-layer plus predictor profile and PLE");
    lie_cuda_qwen4exp_decoder_sizes z={.rows=a->rows,
        .layer_count=a->layer_count,.ple_layer=config->ple_layer};
    void *stream=NULL;lie_cuda_span residual={0},pss={0};
    uint64_t residual_bytes=0,pss_bytes=0;
    uint32_t attention_ordinal=0;
    for(uint32_t i=0;i<a->layer_count;++i) {
        const lie_qwen4exp_layer *profile=lie_qwen4exp_gguf_layer(a->model,i);
        if(!profile)return invalid(e,"Qwen4Exp decoder profile omits a scheduled layer");
        uint32_t kind=0;void *layer_stream=NULL;lie_cuda_span h={0},layer_pss={0};
        uint64_t h_bytes=0,layer_pss_bytes=0;
        lie_status s=layer_validate(&a->layers[i],profile->kind,a->rows,
            &kind,&layer_stream,&h,&h_bytes,&layer_pss,&layer_pss_bytes,e);
        if(s!=LIE_OK)return s;
        if(kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            const lie_cuda_qwen4exp_attention_layer_args *op=a->layers[i].operation.attention;
            if(op->multi_storage) {
                const lie_cuda_attn_multi_binding *binding=op->multi_storage->binding;
                if(!binding||binding->layer!=attention_ordinal)
                    return invalid(e,"Qwen4Exp QSA cohort table ordinal differs from decoder schedule");
            }
            ++attention_ordinal;
        }
        if(attention_readout(&a->layers[i])->mode!=a->mode)
            return invalid(e,"Qwen4Exp decoder layer phase differs from its window");
        if(kind!=profile->kind||!layer_stream||!h.data||!h_bytes||
           !layer_pss.data||!layer_pss_bytes)
            return invalid(e,"Qwen4Exp decoder layer has no common stream or H/PSS state");
        if(!i) {stream=layer_stream;residual=h;residual_bytes=h_bytes;
            pss=layer_pss;pss_bytes=layer_pss_bytes;}
        else if(layer_stream!=stream||h.data!=residual.data||h_bytes!=residual_bytes||
                layer_pss.data!=pss.data||layer_pss_bytes!=pss_bytes)
            return invalid(e,"Qwen4Exp decoder layers must share one ordered stream and mutable H/PSS state");
    }
    lie_status s=a->ple_cohort?
        lie_cuda_qwen4exp_ple_cohort_validate(a->ple_cohort,&z.ple,e):
        lie_cuda_qwen4exp_ple_validate(a->ple,&z.ple,e);
    if(s!=LIE_OK)return s;
    if(a->ple->ple.mode!=a->mode||a->ple->ple.rows!=a->rows||a->ple->ple.stream!=stream||
       a->ple->ple.buffers[LIE_PLE_H].data!=residual.data||
       !a->ple->ple.buffers[LIE_PLE_OUT].data||
       a->ple->ple.buffers[LIE_PLE_OUT].data!=residual.data)
        return invalid(e,"Qwen4Exp PLE must update the decoder's shared in-place H before its scheduled layer");
    /* Preflight every edge before any producer submits work. No fusion may
     * cross PLE, which changes H, or either capture-range boundary. */
    for(uint32_t i=0;i+1u<a->layer_count;++i) {
        if(i+1u==z.ple_layer)continue;
        s=lie_cuda_qwen4exp_hc_grouped_norm_validate(grouped_writeback(&a->layers[i]),
            attention_readout(&a->layers[i+1u]),e);
        if(s!=LIE_OK)return s;
    }
    *out=z;return LIE_OK;
}

static lie_status refresh_pss(const lie_cuda_qwen4exp_decoder_layer *layer,
    lie_error *e) {
    const lie_cuda_qwen4exp_hc_readout_args *r=attention_readout(layer);
    /* Upstream hc_block(mode=0) computes PSS even when no branch is pending.
     * Embedding and PLE replace H without producing these HC partials. Reuse
     * the source-derived ordered reduction; clearing PSS would not normalize H.
     * With HOUT==H mode0 leaves the residual bytes untouched. */
    const lie_cuda_hc_writeback_args write={
        .abi_version=LIE_CUDA_HC_ABI,.struct_bytes=sizeof(write),
        .rows=r->rows,.dims=2560u,.streams=4u,.mode=0u,
        .stream=r->stream,.h=r->h,.hout=r->h,.pss=r->pss};
    return lie_cuda_hc_writeback_enqueue(&write,e);
}

static lie_status enqueue_range(const lie_cuda_qwen4exp_decoder_args *a,
    uint32_t first,uint32_t end,uint32_t include_ple,uint32_t ple_layer,
    lie_error *e) {
    lie_status s=LIE_OK;
    uint32_t normalized=0u;
    if(first==0u&&first<end) {
        s=refresh_pss(&a->layers[first],e);
        if(s!=LIE_OK)return s;
    }
    for(uint32_t i=first;i<end;++i) {
        if(include_ple&&i==ple_layer) {
            s=a->ple_cohort?
                lie_cuda_qwen4exp_ple_cohort_enqueue(a->ple_cohort,e):
                lie_cuda_qwen4exp_ple_enqueue(a->ple,e);
            if(s!=LIE_OK)return s;
            s=refresh_pss(&a->layers[i],e);
            if(s!=LIE_OK)return s;
            normalized=0u;
        }
        const lie_cuda_qwen4exp_decoder_layer *layer=&a->layers[i];
        const lie_cuda_qwen4exp_hc_readout_args *next=
            i+1u<end&&i+1u!=ple_layer?attention_readout(&a->layers[i+1u]):NULL;
        if(layer->kind==LIE_QWEN4EXP_RECURRENT)
            s=lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(
                layer->operation.recurrent,normalized,next,e);
        else
            s=lie_cuda_qwen4exp_attention_layer_continue_enqueue(
                layer->operation.attention,normalized,next,e);
        if(s!=LIE_OK)return s;
        normalized=next?1u:0u;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_decoder_enqueue_before_ple(
    const lie_cuda_qwen4exp_decoder_args *a,lie_error *e) {
    lie_cuda_qwen4exp_decoder_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_decoder_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    return enqueue_range(a,0,sizes.ple_layer,0,sizes.ple_layer,e);
}

lie_status lie_cuda_qwen4exp_decoder_enqueue_from_ple(
    const lie_cuda_qwen4exp_decoder_args *a,lie_error *e) {
    lie_cuda_qwen4exp_decoder_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_decoder_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    return enqueue_range(a,sizes.ple_layer,a->layer_count,1,sizes.ple_layer,e);
}

lie_status lie_cuda_qwen4exp_decoder_enqueue(
    const lie_cuda_qwen4exp_decoder_args *a,lie_error *e) {
    lie_cuda_qwen4exp_decoder_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_decoder_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    s=enqueue_range(a,0,sizes.ple_layer,0,sizes.ple_layer,e);
    if(s!=LIE_OK)return s;
    return enqueue_range(a,sizes.ple_layer,a->layer_count,1,sizes.ple_layer,e);
}
