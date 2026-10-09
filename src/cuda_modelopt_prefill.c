/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/decode.py::prefill_begin/chunk/prefill at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE owns the C17 reactive frontier and shared CUDA sampling policy. */
#include "lie/cuda_modelopt_prefill.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_modelopt_prefill {
    pthread_t owner;int device;
    lie_cuda_modelopt_resources *resources;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_modelopt_resource_view view;
    lie_cuda_modelopt_resource_ticket ticket;
    lie_cuda_modelopt_flow *flow;
    lie_cuda_sampling_streams *sampler;
    lie_cuda_sampling_streams_ticket sample_ticket;
    lie_cuda_modelopt_serial_bind bind;
    lie_cuda_modelopt_step_args step;
    lie_cuda_modelopt_layer_args *layers;
    lie_cuda_modelopt_compute_args output;
    lie_draft_sampling sampling;
    const int32_t *tokens;
    uint64_t *ids;size_t ids_capacity;
    uint64_t sample_position;
    int32_t starts[2],first;
    uint32_t slot,total,committed,rows;
    uint32_t held,flow_active,output_held,prefetched,failed;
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
    r->resources=resources;r->tables=tables;r->sampling=o->sampling;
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
    uint64_t own=sizeof(*r)+(uint64_t)cfg->layers*sizeof(*r->layers)+
        r->ids_capacity*sizeof(*r->ids);
    if(own>=o->metadata_budget_bytes || own>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt prefill metadata exceeds budget");
    r->layers=calloc(cfg->layers,sizeof(*r->layers));
    r->ids=calloc(r->ids_capacity,sizeof(*r->ids));
    if(!r->layers || !r->ids)
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt prefill descriptors");
    lie_cuda_sampling_streams_options sample={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,.struct_bytes=sizeof(sample),
        .slots=1,.max_stream_rows=1,.max_rows=1,.vocabulary=cfg->vocab,
        .sampling=&r->sampling,.device_budget_bytes=o->device_budget_bytes,
        .pinned_budget_bytes=o->pinned_budget_bytes,
        .metadata_budget_bytes=o->metadata_budget_bytes-own};
    s=lie_cuda_sampling_streams_create(memory,completion,&sample,&r->sampler,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_flow_create(tables,completion,&r->flow,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_resources_retire(resources,r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=0;r->failed=0;r->phase=LIE_MODELOPT_PREFILL_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_prefill_begin(lie_cuda_modelopt_prefill *r,
    const int32_t *tokens,uint32_t count,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_IDLE || !tokens || !count ||
       count>r->view.layout->options.capacity)
        return fail(e,LIE_INVALID,"Invalid ModelOpt fresh prompt");
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    for(uint32_t i=0;i<count;++i)
        if(tokens[i]<0 || (uint32_t)tokens[i]>=cfg->vocab)
            return fail(e,LIE_INVALID,"ModelOpt prompt token is outside vocabulary");
    s=lie_cuda_modelopt_resources_borrow(r->resources,&r->view,&r->ticket,e);
    if(s!=LIE_OK)return s;
    r->held=1;
    s=lie_cuda_modelopt_resources_reset(r->resources,r->ticket,e);
    if(s!=LIE_OK)return poison(r,s);
    r->tokens=tokens;r->total=count;r->committed=0;r->prefetched=0;
    r->phase=LIE_MODELOPT_PREFILL_WINDOW;return LIE_OK;
}
static lie_status next_window(lie_cuda_modelopt_prefill *r,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    uint32_t width=r->view.layout->options.prefill_rows;
    uint32_t left=r->total-r->committed;
    r->rows=left<width?left:width;
    uint32_t after=r->committed+r->rows;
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
    lie_status s=lie_cuda_modelopt_resources_step(r->resources,r->ticket,
        &w,&r->bind,&r->step,e);
    if(s!=LIE_OK)return s;
    uint32_t accepted=0;
    s=lie_cuda_modelopt_flow_start(r->flow,&r->step,r->ids,
        r->ids_capacity,&accepted,e);
    if(s==LIE_OK && accepted)r->flow_active=1;
    return s;
}
lie_status lie_cuda_modelopt_prefill_advance(lie_cuda_modelopt_prefill *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || r->phase==LIE_MODELOPT_PREFILL_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt prefill has no active prompt");
    *ready=0;
    if(r->phase==LIE_MODELOPT_PREFILL_WINDOW) {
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
        if(after<r->total) {
            s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
            if(s!=LIE_OK)return poison(r,s);
            r->output_held=0;r->flow_active=0;
            r->committed=after;r->prefetched=0;return LIE_OK;
        }
        r->starts[0]=0;r->starts[1]=1;r->slot=0;
        r->sample_position=r->total;
        lie_cuda_sampling_streams_args a={
            .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,.struct_bytes=sizeof(a),
            .streams=1,.source_rows=1,.single=1,
            .logits=r->output.finish.head.output,
            .guard=r->view.faults->device_result,
            .starts=r->starts,.slots=&r->slot,.positions=&r->sample_position};
        s=lie_cuda_sampling_streams_begin(r->sampler,&a,&r->sample_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->committed=after;r->phase=LIE_MODELOPT_PREFILL_SAMPLE;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_PREFILL_SAMPLE) {
        uint32_t done=0;
        s=lie_cuda_sampling_streams_observe(r->sampler,r->sample_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_sampling_streams_take(r->sampler,r->sample_ticket,&r->first,1,e);
        if(s!=LIE_OK)return poison(r,s);
        r->sample_ticket=(lie_cuda_sampling_streams_ticket){0};
        s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
        if(s!=LIE_OK)return poison(r,s);
        r->output_held=0;r->flow_active=0;
        s=lie_cuda_modelopt_resources_retire(r->resources,r->ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->held=0;r->phase=LIE_MODELOPT_PREFILL_DONE;*ready=1;return LIE_OK;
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
lie_status lie_cuda_modelopt_prefill_release(lie_cuda_modelopt_prefill *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_PREFILL_DONE)
        return fail(e,LIE_INVALID,"ModelOpt prefill has no completed prompt");
    r->tokens=NULL;r->total=0;r->committed=0;r->phase=LIE_MODELOPT_PREFILL_IDLE;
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
    free(r->layers);free(r->ids);free(r);*out=NULL;return LIE_OK;
}
