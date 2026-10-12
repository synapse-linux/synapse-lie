/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/decode.py::prefill_begin/chunk/prefill at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE owns the C17 reactive frontier and shared CUDA sampling policy. */
#include "lie/cuda_modelopt_prefill.h"
#include "cuda_modelopt_sampling_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_modelopt_prefill {
    pthread_t owner;int device;
    lie_cuda_modelopt_resources *resources;
    lie_cuda_memory *memory;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_modelopt_resource_view view;
    lie_cuda_modelopt_resource_ticket ticket;
    lie_cuda_modelopt_flow *flow;
    lie_cuda_sampling_streams *sampler;
    lie_cuda_completion *completion;
    lie_cuda_sampling_streams_options sample_options;
    lie_cuda_sampling_streams_ticket sample_ticket;
    lie_cuda_modelopt_serial_bind bind;
    lie_cuda_modelopt_step_args step;
    lie_cuda_modelopt_layer_args *layers;
    lie_cuda_modelopt_compute_args output;
    lie_draft_sampling sampling;
    lie_cuda_modelopt_reply reply;
    lie_grammar_constraint_window grammar_window;
    lie_cuda_modelopt_kept_point kept;
    lie_cuda_modelopt_kept_point stop_scratch;
    int64_t kept_history[LIE_QWEN_NGRAM_MAX];
    int64_t stop_history[LIE_QWEN_NGRAM_MAX];
    int32_t *kept_tokens;
    uint64_t kept_device_budget,kept_device_bytes;
    const int32_t *tokens;
    uint64_t *ids;size_t ids_capacity;
    uint64_t sample_position;
    int32_t starts[2],first;
    uint32_t slot,total,committed,rows;
    uint32_t held,flow_active,output_held,prefetched,failed,series_started;
    uint32_t keep_at,kept_allocated,kept_valid,stop_scratch_allocated;
    const uint32_t *stops;size_t stop_count;
    lie_cuda_modelopt_prefill_keep_fn keep;
    void *keep_context;
    lie_cuda_modelopt_kept_point *active_kept;
    uint32_t active_point;
    lie_cuda_modelopt_prefill_phase phase;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status check(lie_cuda_modelopt_prefill *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt prefill owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt prefill belongs to another thread");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess) {
        r->failed=1;r->phase=LIE_MODELOPT_PREFILL_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt prefill CUDA device");
    }
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt prefill belongs to another CUDA device");
    if(!allow_failed && r->failed)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt prefill is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cuda_modelopt_prefill *r,lie_status s) {
    r->failed=1;r->phase=LIE_MODELOPT_PREFILL_FAILED;return s;
}
static int reply_valid(const lie_cuda_modelopt_reply *reply) {
    return !reply || ((!!reply->grammar)==(!!reply->mask) &&
        (!!reply->probabilities)==(!!reply->capture));
}
lie_status lie_cuda_modelopt_prefill_create(lie_cuda_modelopt_resources *resources,
    lie_cuda_memory *memory,lie_cuda_completion *completion,
    lie_qwen_ple_pipeline *tables,const lie_cuda_modelopt_prefill_options *o,
    lie_cuda_modelopt_prefill **out,lie_error *e) {
    if(!resources || !memory || !completion || !o || !out || *out ||
       o->abi_version!=LIE_CUDA_MODELOPT_PREFILL_ABI ||
       o->struct_bytes!=sizeof(*o) || !o->device_budget_bytes ||
       !o->pinned_budget_bytes || !o->metadata_budget_bytes)
        return fail(e,LIE_INVALID,"Invalid ModelOpt prefill dependencies or budget");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt prefill CUDA device");
    lie_cuda_modelopt_prefill *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt prefill owner");
    *out=r;r->owner=pthread_self();r->device=device;
    r->resources=resources;r->memory=memory;r->completion=completion;r->tables=tables;
    r->sampling=o->sampling;r->kept_device_budget=o->kept_device_budget_bytes;
    r->failed=1;r->phase=LIE_MODELOPT_PREFILL_FAILED;
    lie_status s=lie_cuda_modelopt_resources_borrow(resources,&r->view,&r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=1;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !cfg->layers || !cfg->vocab || (cfg->ple_count && !tables))
        return fail(e,LIE_INVALID,"ModelOpt prefill lacks a text model or table");
    void *stream=NULL;
    s=lie_cuda_completion_stream(completion,&stream,e);if(s!=LIE_OK)return s;
    lie_cuda_completion_state cs;
    s=lie_cuda_completion_snapshot(completion,&cs,e);if(s!=LIE_OK)return s;
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || stream!=r->view.stream)
        return fail(e,LIE_INVALID,"ModelOpt prefill completion differs from resource queue");
    uint64_t rows=r->view.layout->options.prefill_rows;
    uint64_t heads=cfg->ple_count?cfg->ngram_heads:1;
    if(!rows || !heads || heads>SIZE_MAX/rows ||
       rows*heads>SIZE_MAX/sizeof(*r->ids))
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt prefill index dimensions overflow");
    r->ids_capacity=(size_t)(rows*heads);
    uint64_t token_bytes=o->kept_device_budget_bytes?
        (uint64_t)r->view.layout->options.capacity*sizeof(*r->kept_tokens):0;
    uint64_t own=sizeof(*r)+(uint64_t)cfg->layers*sizeof(*r->layers)+
        r->ids_capacity*sizeof(*r->ids);
    if(token_bytes>UINT64_MAX-own || token_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt kept token storage overflows");
    own+=token_bytes;
    if(own>=o->metadata_budget_bytes || own>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt prefill metadata exceeds budget");
    r->layers=calloc(cfg->layers,sizeof(*r->layers));
    r->ids=calloc(r->ids_capacity,sizeof(*r->ids));
    if(token_bytes)r->kept_tokens=malloc((size_t)token_bytes);
    if(!r->layers || !r->ids || (token_bytes && !r->kept_tokens))
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt prefill descriptors");
    r->sample_options=(lie_cuda_sampling_streams_options){
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,
        .struct_bytes=sizeof(r->sample_options),
        .slots=1,.max_stream_rows=1,.max_rows=1,.vocabulary=cfg->vocab,
        .sampling=&r->sampling,.device_budget_bytes=o->device_budget_bytes,
        .pinned_budget_bytes=o->pinned_budget_bytes,
        .metadata_budget_bytes=o->metadata_budget_bytes-own};
    s=lie_cuda_sampling_streams_create(memory,completion,&r->sample_options,&r->sampler,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_flow_create(tables,completion,&r->flow,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_resources_retire(resources,r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=0;r->failed=0;r->phase=LIE_MODELOPT_PREFILL_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_set_sampling(lie_cuda_modelopt_prefill *r,
    const lie_draft_sampling *sampling,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_IDLE || r->held || r->flow_active ||
       r->output_held || !lie_modelopt_sampling_valid(sampling))
        return fail(e,LIE_INVALID,"ModelOpt prefill sampling requires an idle valid profile");
    if(lie_modelopt_sampling_equal(&r->sampling,sampling))return LIE_OK;
    s=lie_cuda_sampling_streams_close(&r->sampler,e);
    if(s!=LIE_OK)return poison(r,s);
    r->sampling=*sampling;
    s=lie_cuda_sampling_streams_create(r->memory,r->completion,
        &r->sample_options,&r->sampler,e);
    if(s!=LIE_OK)return poison(r,s);
    return LIE_OK;
}
static lie_status kept_allocate_point(lie_cuda_modelopt_prefill *r,
    lie_cuda_modelopt_kept_point *point,int64_t *history,
    uint32_t *allocated,lie_error *e) {
    const lie_cuda_qwen_slot_view *state=r->view.state;
    uint64_t rec=state->rec.bytes/2,conv=state->conv.bytes;
    uint64_t ple=state->ple_tail.bytes;
    if(r->view.state_layout->history_rows>LIE_QWEN_NGRAM_MAX ||
       rec>UINT64_MAX-conv || rec+conv>UINT64_MAX-ple)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt kept State exceeds snapshot budget");
    uint64_t bytes=rec+conv+ple;
    if(bytes>r->kept_device_budget-r->kept_device_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt kept State exceeds snapshot budget");
    r->kept_device_bytes+=bytes;
    *point=(lie_cuda_modelopt_kept_point){
        .abi_version=LIE_CUDA_MODELOPT_KEPT_ABI,
        .struct_bytes=sizeof(*point),
        .history_rows=r->view.state_layout->history_rows,
        .history_capacity=LIE_QWEN_NGRAM_MAX,
        .history=history};
    lie_cuda_span *spans[]={&point->recurrent,&point->convolution,
        &point->ple_tail};
    uint64_t sizes[]={rec,conv,ple};
    *allocated=1;
    for(unsigned i=0;i<3;++i)if(sizes[i]) {
        void *data=NULL;
        lie_status s=lie_cuda_memory_allocate(r->memory,sizes[i],&data,e);
        if(s!=LIE_OK)return s;
        *spans[i]=(lie_cuda_span){data,sizes[i]};
    }
    return LIE_OK;
}
static lie_status begin(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_IDLE || !tokens || !count ||
       count>r->view.layout->options.capacity || keep_at>count ||
       r->kept_allocated || (stop_count && !stops))
        return fail(e,LIE_INVALID,"Invalid ModelOpt fresh prompt");
    if(!reply_valid(reply))
        return fail(e,LIE_INVALID,"Incomplete ModelOpt prefill reply controls");
    uint32_t has_stop=0,has_other_stop=0;
    for(size_t i=0;i<stop_count;++i)
        if(stops[i]>0 && stops[i]<count) {
            has_stop=1;
            if(stops[i]!=keep_at)has_other_stop=1;
        }
    if((keep_at || has_stop) && !r->kept_device_budget)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt kept prompt is not admitted");
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    for(uint32_t i=0;i<count;++i)
        if(tokens[i]<0 || (uint32_t)tokens[i]>=cfg->vocab)
            return fail(e,LIE_INVALID,"ModelOpt prompt token is outside vocabulary");
    s=lie_cuda_modelopt_resources_borrow(r->resources,&r->view,&r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=1;
    if(keep_at || has_stop) {
        s=kept_allocate_point(r,&r->kept,r->kept_history,
            &r->kept_allocated,e);
        if(s!=LIE_OK)return poison(r,s);
        if(keep_at && has_other_stop) {
            s=kept_allocate_point(r,&r->stop_scratch,r->stop_history,
                &r->stop_scratch_allocated,e);
            if(s!=LIE_OK)return poison(r,s);
        }
    }
    s=lie_cuda_modelopt_resources_reset(r->resources,r->ticket,e);
    if(s!=LIE_OK)return poison(r,s);
    if(keep_at)
        memcpy(r->kept_tokens,tokens,(size_t)keep_at*sizeof(*tokens));
    r->tokens=tokens;r->total=count;r->committed=0;r->prefetched=0;
    r->series_started=0;
    r->keep_at=keep_at;r->kept_valid=0;
    r->stops=stops;r->stop_count=stop_count;
    r->keep=keep;r->keep_context=context;
    r->active_kept=NULL;r->active_point=0;
    r->reply=reply?*reply:(lie_cuda_modelopt_reply){0};
    r->phase=LIE_MODELOPT_PREFILL_WINDOW;return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_begin(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,lie_error *e) {
    return begin(r,tokens,count,0,NULL,0,NULL,NULL,NULL,e);
}
lie_status lie_cuda_modelopt_prefill_begin_reply(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!reply)return fail(e,LIE_INVALID,"Missing ModelOpt prefill reply controls");
    return begin(r,tokens,count,0,NULL,0,NULL,NULL,reply,e);
}
lie_status lie_cuda_modelopt_prefill_begin_kept(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,lie_error *e) {
    if(!keep_at)return fail(e,LIE_INVALID,"ModelOpt kept prompt needs a positive point");
    return begin(r,tokens,count,keep_at,NULL,0,NULL,NULL,NULL,e);
}
lie_status lie_cuda_modelopt_prefill_begin_kept_reply(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!keep_at || !reply)
        return fail(e,LIE_INVALID,"ModelOpt kept reply needs a point and controls");
    return begin(r,tokens,count,keep_at,NULL,0,NULL,NULL,reply,e);
}
lie_status lie_cuda_modelopt_prefill_begin_stops(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,lie_error *e) {
    if(!stop_count)return fail(e,LIE_INVALID,"ModelOpt stops require at least one point");
    return begin(r,tokens,count,keep_at,stops,stop_count,keep,context,NULL,e);
}
lie_status lie_cuda_modelopt_prefill_begin_stops_reply(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,uint32_t keep_at,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!stop_count || !reply)
        return fail(e,LIE_INVALID,"ModelOpt stopped reply needs points and controls");
    return begin(r,tokens,count,keep_at,stops,stop_count,keep,context,reply,e);
}
static lie_status begin_resume(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,const uint32_t *stops,
    size_t stop_count,lie_cuda_modelopt_prefill_keep_fn keep,
    void *context,const lie_cuda_modelopt_reply *reply,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_IDLE || !r->kept_valid ||
       !r->kept_allocated || !tokens ||
       count>r->view.layout->options.capacity ||
       !r->kept.position || r->kept.position>=count ||
       (stop_count && !stops))
        return fail(e,LIE_INVALID,"Invalid ModelOpt resumed text prompt");
    if(!reply_valid(reply))
        return fail(e,LIE_INVALID,"Incomplete ModelOpt resumed reply controls");
    if(!r->kept_tokens ||
       memcmp(tokens,r->kept_tokens,(size_t)r->kept.position*sizeof(*tokens)))
        return fail(e,LIE_INVALID,"ModelOpt resumed prompt differs from retained prefix");
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    for(uint32_t i=0;i<count;++i)
        if(tokens[i]<0 || (uint32_t)tokens[i]>=cfg->vocab)
            return fail(e,LIE_INVALID,"ModelOpt resumed prompt token is outside vocabulary");
    s=lie_cuda_modelopt_resources_borrow(r->resources,&r->view,&r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=1;
    uint32_t has_stop=0;
    for(size_t i=0;i<stop_count;++i)
        if(stops[i]>r->kept.position && stops[i]<count)
            {has_stop=1;break;}
    if(has_stop && !r->stop_scratch_allocated) {
        s=kept_allocate_point(r,&r->stop_scratch,r->stop_history,
            &r->stop_scratch_allocated,e);
        if(s!=LIE_OK)return poison(r,s);
    }
    s=lie_cuda_modelopt_resources_restore(r->resources,r->ticket,&r->kept,e);
    if(s!=LIE_OK)return poison(r,s);
    r->tokens=tokens;r->total=count;r->committed=r->kept.position;
    r->prefetched=0;r->keep_at=0;r->series_started=0;
    r->stops=stops;r->stop_count=stop_count;
    r->keep=keep;r->keep_context=context;
    r->active_kept=NULL;r->active_point=0;
    r->reply=reply?*reply:(lie_cuda_modelopt_reply){0};
    r->phase=LIE_MODELOPT_PREFILL_WINDOW;return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_begin_resume(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,lie_error *e) {
    return begin_resume(r,tokens,count,NULL,0,NULL,NULL,NULL,e);
}
lie_status lie_cuda_modelopt_prefill_begin_resume_reply(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!reply)return fail(e,LIE_INVALID,"Missing ModelOpt resumed reply controls");
    return begin_resume(r,tokens,count,NULL,0,NULL,NULL,reply,e);
}
lie_status lie_cuda_modelopt_prefill_begin_resume_stops(
    lie_cuda_modelopt_prefill *r,const int32_t *tokens,uint32_t count,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,lie_error *e) {
    if(!stop_count)return fail(e,LIE_INVALID,"ModelOpt resumed stops require a point");
    return begin_resume(r,tokens,count,stops,stop_count,keep,context,NULL,e);
}
lie_status lie_cuda_modelopt_prefill_begin_resume_stops_reply(
    lie_cuda_modelopt_prefill *r,const int32_t *tokens,uint32_t count,
    const uint32_t *stops,size_t stop_count,
    lie_cuda_modelopt_prefill_keep_fn keep,void *context,
    const lie_cuda_modelopt_reply *reply,lie_error *e) {
    if(!stop_count || !reply)
        return fail(e,LIE_INVALID,"ModelOpt resumed reply needs points and controls");
    return begin_resume(r,tokens,count,stops,stop_count,keep,context,reply,e);
}
static lie_status next_window(lie_cuda_modelopt_prefill *r,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    uint32_t width=r->view.layout->options.prefill_rows;
    uint32_t left=r->total-r->committed;
    r->rows=left<width?left:width;
    uint32_t after=r->committed+r->rows;
    uint32_t next_stop=r->total;
    for(size_t i=0;i<r->stop_count;++i)
        if(r->stops[i]>r->committed && r->stops[i]<next_stop)
            next_stop=r->stops[i];
    if(next_stop<after)after=next_stop;
    if(r->keep_at>r->committed && r->keep_at<after &&
       next_stop<r->total && after==next_stop)
        after=r->keep_at;
    r->rows=after-r->committed;
    uint32_t point=r->keep_at>r->committed && r->keep_at<=after?
        r->keep_at:after==next_stop && next_stop<r->total?after:0;
    r->active_point=point;
    r->active_kept=point?(r->kept_valid && point!=r->keep_at?
        &r->stop_scratch:&r->kept):NULL;
    if(!r->prefetched && after<r->total && cfg->ple_count) {
        uint32_t h=r->view.state_layout->history_rows;
        if(h>LIE_QWEN_NGRAM_MAX)
            return fail(e,LIE_INVALID,"ModelOpt n-gram history exceeds supported width");
        int64_t history[LIE_QWEN_NGRAM_MAX];
        for(uint32_t j=0;j<h;++j) {
            int64_t index=(int64_t)r->rows+(int64_t)j-(int64_t)h;
            history[j]=index>=0?r->tokens[r->committed+(uint32_t)index]:
                r->view.state->history[h+index];
        }
        uint32_t ahead=r->total-after;
        if(ahead>width)ahead=width;
        uint32_t accepted=0;
        lie_status s=lie_cuda_modelopt_rows_prefetch(r->tables,r->view.catalogue,
            history,r->tokens+after,ahead,r->ids,r->ids_capacity,&accepted,e);
        if(s!=LIE_OK)return s;
        r->prefetched=1;
    }
    lie_cuda_modelopt_window w={.prefill=1,.rows=r->rows,
        .logits=after==r->total,.keep=r->rows,
        .tokens=r->tokens+r->committed,.tables=r->tables,
        .layers=r->layers,.layer_capacity=cfg->layers};
    if(r->active_kept) {
        r->active_kept->row=point-r->committed;
        if(r->active_kept->row<r->rows) {
            w.cut_row=r->active_kept->row;
            w.cut_rec=r->active_kept->recurrent;
            w.cut_conv=r->active_kept->convolution;
        }
    }
    lie_status s=lie_cuda_modelopt_resources_step(r->resources,r->ticket,
        &w,&r->bind,&r->step,e);
    if(s!=LIE_OK)return s;
    if(r->active_kept)r->step.kept=r->active_kept;
    /* The ordinary serial prompt has no intermediate HOST observer. As in
     * TensorFold, its chunks can be queued on one stream after the previous
     * pinned staging copies retire. The final completion observes the sticky
     * OR of every chunk's GPU fault words before any token is published. */
    if(!r->keep_at && !r->stop_count && !r->keep &&
       !r->reply.grammar && !r->reply.probabilities &&
       (after<r->total || r->series_started))
        r->step.fault_series=after==r->total?LIE_MODELOPT_FAULT_LAST:
            r->series_started?LIE_MODELOPT_FAULT_MIDDLE:LIE_MODELOPT_FAULT_FIRST;
    uint32_t accepted=0;
    s=lie_cuda_modelopt_flow_start(r->flow,&r->step,r->ids,
        r->ids_capacity,&accepted,e);
    if(s==LIE_OK && accepted)r->flow_active=1;
    return s;
}
static lie_status sample_first_begin(lie_cuda_modelopt_prefill *r,lie_error *e) {
    r->starts[0]=0;r->starts[1]=1;r->slot=0;
    r->sample_position=r->total;
    lie_cuda_sampling_streams_args a={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,.struct_bytes=sizeof(a),
        .streams=1,.source_rows=1,.single=1,
        .logits=r->output.finish.head.output,
        .guard=r->view.faults->device_result,
        .starts=r->starts,.slots=&r->slot,.positions=&r->sample_position};
    lie_status s=lie_cuda_sampling_streams_begin(r->sampler,&a,&r->sample_ticket,e);
    if(s==LIE_OK)r->phase=LIE_MODELOPT_PREFILL_SAMPLE;
    return s;
}
static lie_status finish_first(lie_cuda_modelopt_prefill *r,
    uint32_t *ready,lie_error *e) {
    lie_status s;
    if(r->reply.grammar) {
        s=lie_grammar_constraint_advance(r->reply.grammar,&r->first,1,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
    if(s!=LIE_OK)return s;
    r->output_held=0;r->flow_active=0;
    s=lie_cuda_modelopt_resources_retire(r->resources,r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=0;r->phase=LIE_MODELOPT_PREFILL_DONE;*ready=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_advance(lie_cuda_modelopt_prefill *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || r->phase==LIE_MODELOPT_PREFILL_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt prefill has no active prompt");
    *ready=0;
    if(r->phase==LIE_MODELOPT_PREFILL_WINDOW) {
next_chunk:
        if(!r->flow_active) {
            s=next_window(r,e);if(s!=LIE_OK)return poison(r,s);
            if(!r->flow_active)return LIE_OK;
        }
        uint32_t done=0;
        s=lie_cuda_modelopt_flow_advance(r->flow,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_modelopt_flow_output(r->flow,&r->output,e);
        if(s!=LIE_OK)return poison(r,s);
        r->output_held=1;
        uint32_t after=r->committed+r->rows;
        if(r->output.rows!=r->rows ||
           r->output.finish.logits!=(after==r->total))
            return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt prefill output differs from prompt chunk"));
        if(r->active_point==r->keep_at && r->keep_at)
            r->kept_valid=1;
        if(r->active_point && r->keep) {
            s=r->keep(r->active_point,r->active_kept,r->view.stream,
                r->keep_context,e);
            if(s!=LIE_OK)return poison(r,s);
        }
        if(after<r->total) {
            if(r->step.fault_series==LIE_MODELOPT_FAULT_FIRST ||
               r->step.fault_series==LIE_MODELOPT_FAULT_MIDDLE)
                r->series_started=1;
            s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
            if(s!=LIE_OK)return poison(r,s);
            r->output_held=0;r->flow_active=0;
            r->committed=after;r->prefetched=0;
            /* For the plain prompt this retires a queued output descriptor,
             * not the GPU work; the same-stream final frontier owns it. */
            goto next_chunk;
        }
        r->committed=after;
        if(r->reply.grammar) {
            const int32_t root=0,parent=-1;
            s=lie_grammar_constraint_prepare(r->reply.grammar,&root,&parent,1,
                &r->grammar_window,e);
            if(s!=LIE_OK)return poison(r,s);
            const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(
                r->view.catalogue);
            s=lie_cuda_grammar_mask_begin(r->reply.mask,
                r->output.finish.head.output,cfg->vocab,0,
                &r->grammar_window,r->view.faults->device_result,e);
            if(s!=LIE_OK)return poison(r,s);
            r->phase=LIE_MODELOPT_PREFILL_MASK;return LIE_OK;
        }
        s=sample_first_begin(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_PREFILL_MASK) {
        uint32_t submitted=0;
        s=lie_cuda_grammar_mask_observe(r->reply.mask,&submitted,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!submitted)return LIE_OK;
        s=sample_first_begin(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_PREFILL_SAMPLE) {
        uint32_t done=0;
        s=lie_cuda_sampling_streams_observe(r->sampler,r->sample_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_sampling_streams_take(r->sampler,r->sample_ticket,&r->first,1,e);
        if(s!=LIE_OK)return poison(r,s);
        r->sample_ticket=(lie_cuda_sampling_streams_ticket){0};
        if(r->reply.grammar) {
            s=lie_cuda_grammar_mask_take(r->reply.mask,e);
            if(s!=LIE_OK)return poison(r,s);
        }
        if(r->reply.probabilities) {
            const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(
                r->view.catalogue);
            s=lie_cuda_logprob_capture_binding(r->reply.capture,r->memory,
                r->completion,cfg->vocab,1,1,r->reply.probabilities,e);
            if(s!=LIE_OK)return poison(r,s);
            s=lie_cuda_logprob_capture_begin(r->reply.capture,
                r->output.finish.head.output,1,&r->first,
                &r->sample_position,NULL,1,r->view.faults->device_result,
                r->reply.probabilities,e);
            if(s!=LIE_OK)return poison(r,s);
            r->phase=LIE_MODELOPT_PREFILL_CAPTURE;return LIE_OK;
        }
        s=finish_first(r,ready,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_PREFILL_CAPTURE) {
        uint32_t done=0;
        s=lie_cuda_logprob_capture_observe(r->reply.capture,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_logprob_capture_take(r->reply.capture,e);
        if(s!=LIE_OK)return poison(r,s);
        s=finish_first(r,ready,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_PREFILL_DONE) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt prefill has an invalid phase");
}
lie_status lie_cuda_modelopt_prefill_first(lie_cuda_modelopt_prefill *r,
    int32_t *token,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!token || r->phase!=LIE_MODELOPT_PREFILL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt prefill first token is not ready");
    *token=r->first;return LIE_OK;
}
static lie_status kept_discard(lie_cuda_modelopt_prefill *,lie_error *);
lie_status lie_cuda_modelopt_prefill_release(lie_cuda_modelopt_prefill *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt prefill has no completed prompt");
    if(!r->kept_valid) {
        s=kept_discard(r,e);if(s!=LIE_OK)return s;
    }
    r->tokens=NULL;r->total=0;r->committed=0;
    r->reply=(lie_cuda_modelopt_reply){0};
    r->stops=NULL;r->stop_count=0;r->keep=NULL;r->keep_context=NULL;
    r->active_kept=NULL;r->active_point=0;
    r->phase=LIE_MODELOPT_PREFILL_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_snapshot(lie_cuda_modelopt_prefill *r,
    lie_cuda_modelopt_prefill_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt prefill snapshot destination");
    *out=(lie_cuda_modelopt_prefill_state){r->phase,r->total,r->committed,
        r->phase==LIE_MODELOPT_PREFILL_DONE?(uint32_t)r->first:0,r->failed};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_kept_snapshot(lie_cuda_modelopt_prefill *r,
    lie_cuda_modelopt_prefill_kept_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt kept snapshot destination");
    *out=(lie_cuda_modelopt_prefill_kept_state){
        r->kept_valid && !r->failed &&
            (r->phase==LIE_MODELOPT_PREFILL_IDLE || r->phase==LIE_MODELOPT_PREFILL_DONE),r->kept.position,
        r->kept.history_rows,r->kept_device_bytes};
    return LIE_OK;
}
static lie_status kept_discard(lie_cuda_modelopt_prefill *r,lie_error *e) {
    lie_cuda_modelopt_kept_point *points[]={&r->kept,&r->stop_scratch};
    for(unsigned p=0;p<2;++p) {
        lie_cuda_span *spans[]={&points[p]->recurrent,
            &points[p]->convolution,&points[p]->ple_tail};
        for(unsigned i=0;i<3;++i)if(spans[i]->data) {
            lie_status s=lie_cuda_memory_retire(r->memory,
                (lie_cache_buffer){spans[i]->data,spans[i]->bytes},e);
            if(s!=LIE_OK)return s;
            *spans[i]=(lie_cuda_span){0};
        }
    }
    r->kept_allocated=0;r->stop_scratch_allocated=0;
    r->kept_valid=0;r->kept_device_bytes=0;
    r->kept=(lie_cuda_modelopt_kept_point){0};
    r->stop_scratch=(lie_cuda_modelopt_kept_point){0};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_kept_discard(lie_cuda_modelopt_prefill *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_IDLE &&
       r->phase!=LIE_MODELOPT_PREFILL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt kept point still has an active prompt");
    return kept_discard(r,e);
}
lie_status lie_cuda_modelopt_prefill_close(lie_cuda_modelopt_prefill **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt prefill close destination");
    lie_cuda_modelopt_prefill *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!r->failed && r->phase!=LIE_MODELOPT_PREFILL_IDLE &&
       r->phase!=LIE_MODELOPT_PREFILL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt prefill retains an active prompt");
    if(r->failed && r->sampler) {
        s=lie_cuda_sampling_streams_abort(r->sampler,e);if(s!=LIE_OK)return s;
    }
    if(r->output_held && r->flow) {
        s=lie_cuda_modelopt_flow_output_retire(r->flow,e);if(s!=LIE_OK)return s;
        r->output_held=0;
    }
    s=lie_cuda_sampling_streams_close(&r->sampler,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_flow_close(&r->flow,e);if(s!=LIE_OK)return s;
    if(r->held) {
        s=lie_cuda_modelopt_resources_retire(r->resources,r->ticket,e);
        if(s!=LIE_OK)return s;
        r->held=0;
    }
    s=kept_discard(r,e);if(s!=LIE_OK)return s;
    free(r->layers);free(r->ids);free(r->kept_tokens);free(r);*out=NULL;return LIE_OK;
}
