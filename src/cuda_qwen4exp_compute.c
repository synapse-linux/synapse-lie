/* SPDX-License-Identifier: MIT */
/* One ordered C17 forward submission for the Antirez Qwen4Exp AR profile. */
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_qwen4exp_ple_upload.h"
#include <stdint.h>
#include <stdio.h>

enum { HIDDEN=2560u,STREAMS=4u,PSS_CHUNKS=10u };

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int empty_view(const lie_cuda_qwen4exp_tensor_view *v) {
    if(!v)return 1;
    if(v->encoded.data||v->encoded.bytes||v->type||v->rank)return 0;
    for(unsigned i=0;i<LIE_GGUF_RANK_LIMIT;++i)if(v->dimensions[i])return 0;
    return 1;
}
static int pointer_at(lie_cuda_span base,uint64_t offset,const void *p) {
    uintptr_t b=(uintptr_t)base.data;
    return base.data&&offset<=UINTPTR_MAX-b&&(const void *)(b+(uintptr_t)offset)==p;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}
static int span_has(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&!(p%alignment)&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static lie_status bind(const lie_cuda_qwen4exp_compute_args *a,
    lie_cuda_qwen4exp_embedding_args *embedding,
    lie_cuda_qwen4exp_decoder_args *decoder,
    lie_cuda_qwen4exp_head_args *head,lie_error *e) {
    if(!a||!embedding||!decoder||!head||!a->model||!a->weights)
        return invalid(e,"Qwen4Exp forward requires a model catalogue and loaded weight owner");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(a->model);
    const lie_qwen4exp_global *global=lie_qwen4exp_gguf_global(a->model);
    if(!config||!global)return invalid(e,"Qwen4Exp model catalogue is incomplete");
    *embedding=a->embedding;
    if(!empty_view(&embedding->table))
        return invalid(e,"Qwen4Exp forward binds token embedding weights from its model owner");
    if((embedding->vocabulary&&embedding->vocabulary!=config->vocabulary)||
       (embedding->hidden&&embedding->hidden!=config->hidden)||
       (embedding->copies&&embedding->copies!=STREAMS))
        return invalid(e,"Qwen4Exp embedding dimensions differ from the model profile");
    embedding->vocabulary=config->vocabulary;embedding->hidden=config->hidden;
    embedding->copies=STREAMS;
    lie_status s=lie_cuda_qwen4exp_weights_view(a->weights,&global->embedding,
        &embedding->table,e);if(s!=LIE_OK)return s;

    *decoder=a->decoder;
    if(decoder->model&&decoder->model!=a->model)
        return invalid(e,"Qwen4Exp decoder references another model catalogue");
    decoder->model=a->model;
    if(decoder->rows!=embedding->rows)
        return invalid(e,"Qwen4Exp embedding and decoder row counts differ");

    *head=a->head;
    if((head->model&&head->model!=a->model)||(head->weights&&head->weights!=a->weights))
        return invalid(e,"Qwen4Exp final head references another model or weight owner");
    head->model=a->model;head->weights=a->weights;
    if(head->mixer.epsilon!=(float)config->rms_epsilon)
        return invalid(e,"Qwen4Exp final HC epsilon differs from the model metadata");
    return LIE_OK;
}

static lie_status completion_status_args(const lie_cuda_qwen4exp_compute_args *a,
    const lie_cuda_qwen4exp_embedding_args *embedding,
    const lie_cuda_qwen4exp_decoder_args *decoder,
    lie_cuda_span sources[LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT],
    lie_cuda_qwen4exp_status_args *out,lie_error *e) {
    if(!a||!embedding||!decoder||!sources||!out||!decoder->ple||!decoder->layers)
        return invalid(e,"Qwen4Exp completion status requires the full decoder graph");
    uint32_t count=0;
    sources[count++]=embedding->status;
    if(decoder->ple_cohort) {
        for(uint32_t i=0;i<decoder->ple_cohort->segment_count;++i) {
            if(count>=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
                return invalid(e,"Qwen4Exp cohort PLE has too many sticky status sources");
            sources[count++]=decoder->ple_cohort->segments[i].status;
        }
    } else sources[count++]=decoder->ple->ple.buffers[LIE_PLE_STATUS];
    for(uint32_t i=0;i<decoder->layer_count;++i) {
        const lie_cuda_qwen4exp_decoder_layer *layer=&decoder->layers[i];
        if(layer->kind==LIE_QWEN4EXP_RECURRENT) {
            if(!layer->operation.recurrent)
                return invalid(e,"Qwen4Exp recurrent layer has no status owner");
            if(count>=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
                return invalid(e,"Qwen4Exp forward has too many sticky status sources");
            sources[count++]=layer->operation.recurrent->recurrent.status;
            if(count>=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
                return invalid(e,"Qwen4Exp forward has too many sticky status sources");
            sources[count++]=layer->operation.recurrent->ffn.moe.status;
        } else if(layer->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            if(!layer->operation.attention)
                return invalid(e,"Qwen4Exp QSA layer has no status owner");
            if(count>=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
                return invalid(e,"Qwen4Exp forward has too many sticky status sources");
            /* Keep the attention-gate result separate from the subsequent MoE
             * status. The routed gate/up kernel resets its sticky word; if it
             * were shared, a QSA numerical fault could disappear before the
             * final state commit check. */
            sources[count++]=layer->operation.attention->attention.gate.status;
            if(count>=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT)
                return invalid(e,"Qwen4Exp forward has too many sticky status sources");
            sources[count++]=layer->operation.attention->ffn.moe.status;
        } else return invalid(e,"Qwen4Exp layer kind has no status owner");
    }
    *out=(lie_cuda_qwen4exp_status_args){
        .abi_version=LIE_CUDA_QWEN4EXP_STATUS_ABI,
        .struct_bytes=sizeof(*out),.source_count=count,.stream=embedding->stream,
        .sources=sources,.result=a->completion_status};
    return LIE_OK;
}

static int completion_status_aliases_outputs(const lie_cuda_qwen4exp_compute_args *a,
    const lie_cuda_qwen4exp_embedding_args *embedding,
    const lie_cuda_qwen4exp_decoder_args *decoder,
    const lie_cuda_qwen4exp_head_args *head,
    const lie_cuda_qwen4exp_compute_sizes *sizes,lie_cuda_span pss) {
    const lie_cuda_span result=a->completion_status;
    if(overlaps(result,sizeof(uint32_t),embedding->output,sizes->embedding.output_bytes)||
       overlaps(result,sizeof(uint32_t),head->logits,sizes->head.logits_bytes)||
       overlaps(result,sizeof(uint32_t),pss,pss.bytes)||
       overlaps(result,sizeof(uint32_t),decoder->ple->tail_candidate,
           sizes->decoder.ple.tail_candidate_bytes)||
       overlaps(result,sizeof(uint32_t),decoder->ple->ple.buffers[LIE_PLE_TAIL],
           decoder->ple->ple.buffers[LIE_PLE_TAIL].bytes))return 1;
    if(decoder->ple_cohort)for(uint32_t i=0;i<decoder->ple_cohort->segment_count;++i) {
        const lie_cuda_qwen4exp_ple_cohort_segment *s=decoder->ple_cohort->segments+i;
        if(overlaps(result,sizeof(uint32_t),s->candidate,
                sizes->decoder.ple.tail_candidate_bytes)||
           overlaps(result,sizeof(uint32_t),s->tail,s->tail.bytes)||
           overlaps(result,sizeof(uint32_t),s->status,sizeof(uint32_t)))return 1;
    }
    for(uint32_t i=0;i<decoder->layer_count;++i) {
        const lie_cuda_qwen4exp_decoder_layer *layer=&decoder->layers[i];
        if(layer->kind==LIE_QWEN4EXP_RECURRENT) {
            const lie_cuda_gdn_args *g=&layer->operation.recurrent->recurrent.gdn;
            if(overlaps(result,sizeof(uint32_t),g->buffers[LIE_GDN_STATE_OUT],
                    g->buffers[LIE_GDN_STATE_OUT].bytes)||
               overlaps(result,sizeof(uint32_t),g->buffers[LIE_GDN_CONV_OUT],
                    g->buffers[LIE_GDN_CONV_OUT].bytes))return 1;
        } else {
            const lie_cuda_qwen4exp_attention_args *t=&layer->operation.attention->attention;
            const lie_cuda_span cache[]={t->prep.k,t->prep.v,t->prep.index_keys,t->index.pooled};
            for(unsigned j=0;j<sizeof(cache)/sizeof(cache[0]);++j)
                if(overlaps(result,sizeof(uint32_t),cache[j],cache[j].bytes))return 1;
        }
    }
    return 0;
}

lie_status lie_cuda_qwen4exp_compute_validate(const lie_cuda_qwen4exp_compute_args *a,
    lie_cuda_qwen4exp_compute_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_COMPUTE_ABI||
       a->struct_bytes!=sizeof(*a))
        return invalid(e,"Invalid Qwen4Exp compute ABI");
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_status s=bind(a,&embedding,&decoder,&head,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_compute_sizes z={0};
    s=lie_cuda_qwen4exp_embedding_validate(&embedding,&z.embedding,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_decoder_validate(&decoder,&z.decoder,e);if(s!=LIE_OK)return s;
    uint64_t ple_words_bytes=z.decoder.ple.ple.bytes[LIE_PLE_WORDS];
    if(!ple_words_bytes||!span_has(a->ple_words_host,ple_words_bytes,2u))
        return invalid(e,"Qwen4Exp forward requires gathered PLE rows in a sufficiently sized host span");
    s=lie_cuda_qwen4exp_head_validate(&head,&z.head,e);if(s!=LIE_OK)return s;
    if(head.mixer.mode!=decoder.mode)
        return invalid(e,"Qwen4Exp final head phase differs from its decoder window");
    const lie_qwen4exp_layer *profile=lie_qwen4exp_gguf_layer(a->model,0);
    if(!profile||!decoder.layers||!decoder.ple)
        return invalid(e,"Qwen4Exp forward has no first layer or PLE descriptor");
    lie_cuda_span h={0},pss={0};void *stream=NULL;
    if(profile->kind==LIE_QWEN4EXP_RECURRENT) {
        const lie_cuda_qwen4exp_recurrent_layer_args *layer=decoder.layers[0].operation.recurrent;
        if(!layer)return invalid(e,"Qwen4Exp first recurrent layer is missing");
        h=layer->attention_readout.h;pss=layer->attention_readout.pss;
        stream=layer->attention_readout.stream;
    } else if(profile->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
        const lie_cuda_qwen4exp_attention_layer_args *layer=decoder.layers[0].operation.attention;
        if(!layer)return invalid(e,"Qwen4Exp first QSA layer is missing");
        h=layer->attention_readout.h;pss=layer->attention_readout.pss;
        stream=layer->attention_readout.stream;
    } else return invalid(e,"Qwen4Exp first layer kind is unsupported");
    if(embedding.stream!=stream||decoder.ple->ple.stream!=stream||head.mixer.stream!=stream||
       embedding.output.data!=h.data||decoder.ple->ple.buffers[LIE_PLE_H].data!=h.data||
       decoder.ple->ple.buffers[LIE_PLE_OUT].data!=h.data)
        return invalid(e,"Qwen4Exp forward stages do not share the ordered stream and embedding residual");
    if(head.mixer.rows!=decoder.rows&&head.mixer.rows!=1u)
        return invalid(e,"Qwen4Exp head must consume all rows or the final prefill row");
    uint64_t h_row=(uint64_t)STREAMS*HIDDEN*2u;
    uint64_t pss_row=(uint64_t)PSS_CHUNKS*STREAMS*sizeof(float);
    uint64_t h_offset=head.mixer.rows==decoder.rows?0u:(uint64_t)(decoder.rows-1u)*h_row;
    uint64_t pss_offset=head.mixer.rows==decoder.rows?0u:(uint64_t)(decoder.rows-1u)*pss_row;
    if(!pointer_at(embedding.output,h_offset,head.mixer.h.data)||
       !pointer_at(pss,pss_offset,head.mixer.pss.data)||
       h_offset>z.embedding.output_bytes||z.head.mixer.h_bytes>z.embedding.output_bytes-h_offset||
       pss_offset>pss.bytes||z.head.mixer.pss_bytes>pss.bytes-pss_offset)
        return invalid(e,"Qwen4Exp final HC readout is not bound to the selected decoder rows");
    lie_cuda_span status_sources[LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT];
    lie_cuda_qwen4exp_status_args status_args;
    s=completion_status_args(a,&embedding,&decoder,status_sources,&status_args,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_status_validate(&status_args,&z.status,e);if(s!=LIE_OK)return s;
    if(completion_status_aliases_outputs(a,&embedding,&decoder,&head,&z,pss))
        return invalid(e,"Qwen4Exp completion status aliases a forward output or candidate state");
    *out=z;return LIE_OK;
}

static lie_status enqueue_before_ple(const lie_cuda_qwen4exp_embedding_args *embedding,
    const lie_cuda_qwen4exp_decoder_args *decoder,lie_error *e) {
    lie_status s;
    /* Every GDN status is sticky for one forward window. Clear all recurrent
     * words first, before any operation can report a new fault. Duplicate
     * spans are harmless here because every clear precedes all model work. */
    for(uint32_t i=0;i<decoder->layer_count;++i) {
        const lie_cuda_qwen4exp_decoder_layer *layer=&decoder->layers[i];
        if(layer->kind!=LIE_QWEN4EXP_RECURRENT)continue;
        s=lie_cuda_qwen4exp_gdn_status_reset_enqueue(embedding->stream,
            layer->operation.recurrent->recurrent.status,e);
        if(s!=LIE_OK)return s;
    }
    /* Joined PLE uses one sticky numerical word per request State. Reset all
     * of them on the same ordered queue before any embedding/layer work can
     * report a new fault; the serial PLE status remains graph-owned. */
    if(decoder->ple_cohort) {
        for(uint32_t i=0;i<decoder->ple_cohort->segment_count;++i) {
            s=lie_cuda_qwen4exp_gdn_status_reset_enqueue(embedding->stream,
                decoder->ple_cohort->segments[i].status,e);
            if(s!=LIE_OK)return s;
        }
    }
    s=lie_cuda_qwen4exp_embedding_enqueue(embedding,e);if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_decoder_enqueue_before_ple(decoder,e);
}

static lie_status enqueue_from_ple(const lie_cuda_qwen4exp_compute_args *a,
    const lie_cuda_qwen4exp_compute_sizes *sizes,
    const lie_cuda_qwen4exp_embedding_args *embedding,
    const lie_cuda_qwen4exp_decoder_args *decoder,
    const lie_cuda_qwen4exp_head_args *head,uint32_t logits,lie_error *e) {
    lie_status s;
    s=lie_cuda_qwen4exp_ple_words_upload_enqueue(a->ple_words_host,
        decoder->ple->ple.buffers[LIE_PLE_WORDS],sizes->decoder.ple.ple.bytes[LIE_PLE_WORDS],
        embedding->stream,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_decoder_enqueue_from_ple(decoder,e);if(s!=LIE_OK)return s;
    if(logits) {
        s=lie_cuda_qwen4exp_head_enqueue(head,e);if(s!=LIE_OK)return s;
    }
    lie_cuda_span status_sources[LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT];
    lie_cuda_qwen4exp_status_args status_args;
    s=completion_status_args(a,embedding,decoder,status_sources,&status_args,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen4exp_status_enqueue(&status_args,e);
}

static lie_status bind_validated(const lie_cuda_qwen4exp_compute_args *a,
    lie_cuda_qwen4exp_compute_sizes *sizes,
    lie_cuda_qwen4exp_embedding_args *embedding,
    lie_cuda_qwen4exp_decoder_args *decoder,
    lie_cuda_qwen4exp_head_args *head,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_compute_validate(a,sizes,e);
    if(s!=LIE_OK)return s;
    return bind(a,embedding,decoder,head,e);
}

lie_status lie_cuda_qwen4exp_compute_enqueue_before_ple(
    const lie_cuda_qwen4exp_compute_args *a,lie_error *e) {
    lie_cuda_qwen4exp_compute_sizes sizes;
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_status s=bind_validated(a,&sizes,&embedding,&decoder,&head,e);
    if(s!=LIE_OK)return s;
    return enqueue_before_ple(&embedding,&decoder,e);
}

lie_status lie_cuda_qwen4exp_compute_enqueue_from_ple(
    const lie_cuda_qwen4exp_compute_args *a,lie_error *e) {
    lie_cuda_qwen4exp_compute_sizes sizes;
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_status s=bind_validated(a,&sizes,&embedding,&decoder,&head,e);
    if(s!=LIE_OK)return s;
    return enqueue_from_ple(a,&sizes,&embedding,&decoder,&head,1u,e);
}

lie_status lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(
    const lie_cuda_qwen4exp_compute_args *a,lie_error *e) {
    lie_cuda_qwen4exp_compute_sizes sizes;
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_status s=bind_validated(a,&sizes,&embedding,&decoder,&head,e);
    if(s!=LIE_OK)return s;
    return enqueue_from_ple(a,&sizes,&embedding,&decoder,&head,0u,e);
}

lie_status lie_cuda_qwen4exp_compute_enqueue(const lie_cuda_qwen4exp_compute_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_compute_sizes sizes;
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_status s=bind_validated(a,&sizes,&embedding,&decoder,&head,e);
    if(s!=LIE_OK)return s;
    s=enqueue_before_ple(&embedding,&decoder,e);if(s!=LIE_OK)return s;
    return enqueue_from_ple(a,&sizes,&embedding,&decoder,&head,1u,e);
}
