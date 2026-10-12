/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/decode.py::serial_decode/mtp_decode sampling order
 * at 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE owns the C17 reactive frontier and the shared CUDA sampler. */
#include "lie/cuda_modelopt_decode.h"
#include "cuda_modelopt_sampling_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_modelopt_decode {
    pthread_t owner;
    int device;
    lie_cuda_modelopt_resources *resources;
    lie_cuda_memory *memory;
    lie_cuda_completion *completion;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_modelopt_resource_view view;
    lie_cuda_modelopt_resource_ticket resource_ticket;
    lie_cuda_modelopt_flow *flow;
    lie_cuda_modelopt_graph *graph;
    lie_cuda_sampling_streams *sampler;
    lie_cuda_sampling_streams_options sample_options;
    lie_cuda_sampling_streams_ticket sample_ticket;
    lie_cuda_modelopt_serial_bind bind;
    lie_cuda_modelopt_step_args step;
    lie_cuda_modelopt_layer_args *layers;
    lie_cuda_modelopt_compute_args output;
    lie_draft_sampling sampling;
    lie_cuda_modelopt_reply reply;
    lie_grammar_constraint_window grammar_window;
    uint64_t *ids,*positions;
    int32_t *tokens,*picks;
    int32_t starts[2];uint32_t slot;
    uint32_t rows,remaining,stop_eos,kept,emitted,start_position;
    uint32_t resource_held,output_held,borrowed,failed;
    uint32_t warm_active,warm_done,warm_rows,warm_next,warm_parity,warm_issued;
    uint32_t warm_cur[LIE_QWEN_MLX_LAYERS];
    uint64_t rounds,ids_capacity;
    lie_cuda_modelopt_decode_phase phase;
};
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status check(lie_cuda_modelopt_decode *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt decode owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt decode belongs to another thread");
    int device;
    cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess) {
        r->failed=1;r->phase=LIE_MODELOPT_DECODE_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt decode CUDA device");
    }
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt decode belongs to another CUDA device");
    if(!allow_failed && r->failed)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt decode is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cuda_modelopt_decode *r,lie_status status) {
    r->failed=1;r->phase=LIE_MODELOPT_DECODE_FAILED;return status;
}
static int eos(const lie_qwen_mlx_config *cfg,int32_t token) {
    for(uint32_t i=0;i<cfg->eos_count;++i)
        if((uint32_t)token==cfg->eos[i])return 1;
    return 0;
}
lie_status lie_cuda_modelopt_decode_create(lie_cuda_modelopt_resources *resources,
    lie_cuda_memory *memory,lie_cuda_completion *completion,
    lie_qwen_ple_pipeline *tables,const lie_cuda_modelopt_decode_options *o,
    lie_cuda_modelopt_decode **out,lie_error *e) {
    if(!resources || !memory || !completion || !o || !out || *out ||
       o->abi_version!=LIE_CUDA_MODELOPT_DECODE_ABI || o->struct_bytes!=sizeof(*o) ||
       !o->device_budget_bytes || !o->pinned_budget_bytes ||
       !o->metadata_budget_bytes || o->disable_graphs>1)
        return fail(e,LIE_INVALID,"Invalid ModelOpt decode dependencies or budget");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt decode CUDA device");
    lie_cuda_modelopt_decode *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt decode owner");
    *out=r;r->owner=pthread_self();r->device=device;r->resources=resources;
    r->memory=memory;r->completion=completion;
    r->tables=tables;
    r->sampling=o->sampling;r->failed=1;r->phase=LIE_MODELOPT_DECODE_FAILED;
    lie_status s=lie_cuda_modelopt_resources_borrow(resources,&r->view,
        &r->resource_ticket,e);if(s!=LIE_OK)return s;
    r->resource_held=1;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       (cfg->ple_count && !tables) || !cfg->vocab || !cfg->layers ||
       !r->view.layout || !r->view.faults)
        return fail(e,LIE_INVALID,"ModelOpt decode resources lack a text model");
    void *stream=NULL;
    s=lie_cuda_completion_stream(completion,&stream,e);if(s!=LIE_OK)return s;
    lie_cuda_completion_state cs;
    s=lie_cuda_completion_snapshot(completion,&cs,e);if(s!=LIE_OK)return s;
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || stream!=r->view.stream)
        return fail(e,LIE_INVALID,"ModelOpt decode completion differs from resource queue");
    uint64_t rows=r->view.layout->decode_rows,heads=cfg->ple_count?cfg->ngram_heads:1;
    if(!rows || !heads || rows>SIZE_MAX/sizeof(*r->positions) ||
       heads>SIZE_MAX/sizeof(*r->ids)/rows)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt decode metadata dimensions overflow");
    r->ids_capacity=rows*heads;
    uint64_t own=sizeof(*r)+(uint64_t)cfg->layers*sizeof(*r->layers)+
        r->ids_capacity*sizeof(*r->ids)+rows*(sizeof(*r->positions)+
        sizeof(*r->tokens)+sizeof(*r->picks));
    if(own>o->metadata_budget_bytes || own>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt decode metadata exceeds budget");
    r->layers=calloc(cfg->layers,sizeof(*r->layers));
    r->ids=calloc((size_t)r->ids_capacity,sizeof(*r->ids));
    r->positions=calloc((size_t)rows,sizeof(*r->positions));
    r->tokens=calloc((size_t)rows,sizeof(*r->tokens));
    r->picks=calloc((size_t)rows,sizeof(*r->picks));
    if(!r->layers || !r->ids || !r->positions || !r->tokens || !r->picks)
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt decode metadata");
    uint64_t graph_metadata=0;
    if(!o->disable_graphs) {
        lie_cuda_modelopt_graph_options graph={
            .max_rows=(uint32_t)rows,
            .capacity=r->view.layout->options.capacity,
            .layers=cfg->layers,
            .metadata_budget_bytes=o->metadata_budget_bytes-own};
        s=lie_cuda_modelopt_graph_create(memory,&graph,&r->graph,e);
        if(s!=LIE_OK)return s;
        lie_cuda_modelopt_graph_state state;
        s=lie_cuda_modelopt_graph_snapshot(r->graph,&state,e);
        if(s!=LIE_OK)return s;
        graph_metadata=state.metadata_bytes;
    }
    r->sample_options=(lie_cuda_sampling_streams_options){
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,
        .struct_bytes=sizeof(r->sample_options),
        .slots=1,.max_stream_rows=(uint32_t)rows,.max_rows=(uint32_t)rows,
        .vocabulary=cfg->vocab,.sampling=&r->sampling,
        .device_budget_bytes=o->device_budget_bytes,
        .pinned_budget_bytes=o->pinned_budget_bytes,
        .metadata_budget_bytes=o->metadata_budget_bytes-own-graph_metadata};
    s=lie_cuda_sampling_streams_create(memory,completion,&r->sample_options,&r->sampler,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_flow_create(tables,completion,&r->flow,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_resources_retire(resources,r->resource_ticket,e);
    if(s!=LIE_OK)return s;
    r->resource_held=0;
    r->failed=0;r->phase=LIE_MODELOPT_DECODE_IDLE;return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_set_sampling(lie_cuda_modelopt_decode *r,
    const lie_draft_sampling *sampling,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_DECODE_IDLE || r->warm_active || r->warm_done ||
       r->resource_held || r->output_held || r->borrowed ||
       !lie_modelopt_sampling_valid(sampling))
        return fail(e,LIE_INVALID,"ModelOpt decode sampling requires an idle valid profile");
    if(lie_modelopt_sampling_equal(&r->sampling,sampling))return LIE_OK;
    s=lie_cuda_sampling_streams_close(&r->sampler,e);
    if(s!=LIE_OK)return poison(r,s);
    r->sampling=*sampling;
    s=lie_cuda_sampling_streams_create(r->memory,r->completion,
        &r->sample_options,&r->sampler,e);
    if(s!=LIE_OK)return poison(r,s);
    return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_begin(lie_cuda_modelopt_decode *r,
    const lie_cuda_modelopt_decode_window *w,uint32_t *accepted,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
    if(!w || !accepted || r->warm_active || r->warm_done ||
       r->phase!=LIE_MODELOPT_DECODE_IDLE ||
       w->abi_version!=LIE_CUDA_MODELOPT_DECODE_ABI || w->struct_bytes!=sizeof(*w) ||
       !w->rows || w->rows>r->view.layout->decode_rows || !w->remaining ||
       w->stop_eos>1 || w->disable_graphs>1 || !w->tokens || !cfg ||
       (w->reply && (((!!w->reply->grammar)!=(!!w->reply->mask)) ||
        ((!!w->reply->probabilities)!=(!!w->reply->capture)) ||
        (w->reply->grammar && w->rows!=1) ||
        (w->reply->probabilities && w->rows!=1))) ||
       !r->view.position)
        return fail(e,LIE_INVALID,"Invalid ModelOpt decode window");
    *accepted=0;
    for(uint32_t i=0;i<w->rows;++i)
        if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=cfg->vocab)
            return fail(e,LIE_INVALID,"ModelOpt decode token is outside vocabulary");
    s=lie_cuda_modelopt_resources_borrow(r->resources,&r->view,
        &r->resource_ticket,e);
    if(s!=LIE_OK)return s;
    r->resource_held=1;
    /* The serial twin can replace the State while this decoder is idle.
     * Inspect its position only after refreshing the resource loan. */
    if(*r->view.position>r->view.layout->options.capacity ||
       w->rows>r->view.layout->options.capacity-*r->view.position) {
        s=lie_cuda_modelopt_resources_retire(r->resources,
            r->resource_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->resource_held=0;
        return fail(e,LIE_INVALID,"ModelOpt decode window exceeds active State capacity");
    }
    r->reply=w->reply?*w->reply:(lie_cuda_modelopt_reply){0};
    memcpy(r->tokens,w->tokens,(size_t)w->rows*sizeof(*r->tokens));
    r->rows=w->rows;r->remaining=w->remaining;r->stop_eos=w->stop_eos;
    r->start_position=*r->view.position;
    for(uint32_t i=0;i<w->rows;++i)r->positions[i]=(uint64_t)r->start_position+1+i;
    lie_cuda_modelopt_window window={.rows=w->rows,.logits=1,.tokens=r->tokens,
        .tables=r->tables,
        .layers=r->layers,.layer_capacity=cfg->layers};
    if(r->graph && !w->disable_graphs) {
        s=lie_cuda_modelopt_graph_bucket(r->view.layout->options.capacity,
            r->start_position+w->rows,&window.context,e);
        if(s!=LIE_OK)return poison(r,s);
    }
    s=lie_cuda_modelopt_resources_step(r->resources,r->resource_ticket,
        &window,&r->bind,&r->step,e);
    if(s!=LIE_OK)return poison(r,s);
    r->step.graph=w->disable_graphs?NULL:r->graph;
    s=lie_cuda_modelopt_flow_start(r->flow,&r->step,r->ids,
        (size_t)r->ids_capacity,accepted,e);
    if(s!=LIE_OK)return poison(r,s);
    if(*accepted)r->phase=LIE_MODELOPT_DECODE_FORWARD;
    else {
        s=lie_cuda_modelopt_resources_retire(r->resources,r->resource_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->resource_held=0;
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_graph_warm_begin(lie_cuda_modelopt_decode *r,
    uint32_t rows,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen_slot_layout *layout=r->view.state_layout;
    if(!r->graph || !layout || !r->view.state || !r->view.state->cur ||
       !r->view.position || *r->view.position ||
       layout->linear_layers>LIE_QWEN_MLX_LAYERS ||
       r->phase!=LIE_MODELOPT_DECODE_IDLE || r->warm_active || r->warm_done ||
       r->resource_held || r->output_held || r->borrowed)
        return fail(e,LIE_INVALID,"ModelOpt graph warm requires an idle fresh State");
    if(!rows)rows=r->view.layout->decode_rows;
    if(!rows || rows>r->view.layout->decode_rows ||
       rows>r->view.layout->options.capacity)
        return fail(e,LIE_INVALID,"ModelOpt graph warm rows exceed decode capacity");
    s=lie_cuda_modelopt_resources_borrow(r->resources,&r->view,
        &r->resource_ticket,e);
    if(s!=LIE_OK)return s;
    r->resource_held=1;
    for(uint32_t i=0;i<layout->linear_layers;++i)
        r->warm_cur[i]=r->view.state->cur[i];
    r->warm_rows=rows;r->warm_next=1;r->warm_parity=0;
    r->warm_issued=0;r->warm_active=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_graph_warm_advance(lie_cuda_modelopt_decode *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || (!r->warm_active && !r->warm_done))
        return fail(e,LIE_INVALID,"ModelOpt graph warm has no active frontier");
    *ready=0;if(r->warm_done) {*ready=1;return LIE_OK;}
next_graph:
    if(!r->warm_issued) {
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
        const lie_cuda_qwen_slot_layout *layout=r->view.state_layout;
        if(!cfg || !layout || !r->view.state ||
           !r->view.state->cur || *r->view.position)
            return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt graph warm State changed"));
        for(uint32_t i=0;i<layout->linear_layers;++i)
            r->view.state->cur[i]=r->warm_parity;
        memset(r->tokens,0,(size_t)r->warm_next*sizeof(*r->tokens));
        lie_cuda_modelopt_window window={.rows=r->warm_next,.logits=1,
            .tokens=r->tokens,.tables=r->tables,.layers=r->layers,
            .layer_capacity=cfg->layers};
        s=lie_cuda_modelopt_graph_bucket(r->view.layout->options.capacity,
            r->warm_next,&window.context,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_resources_step(r->resources,r->resource_ticket,
            &window,&r->bind,&r->step,e);
        if(s!=LIE_OK)return poison(r,s);
        r->step.graph=r->graph;
        uint32_t accepted=0;
        s=lie_cuda_modelopt_flow_start(r->flow,&r->step,r->ids,
            (size_t)r->ids_capacity,&accepted,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!accepted)return LIE_OK;
        r->warm_issued=1;
    }
    uint32_t complete=0;
    s=lie_cuda_modelopt_flow_advance(r->flow,&complete,e);
    if(s!=LIE_OK)return poison(r,s);
    if(!complete)return LIE_OK;
    lie_cuda_modelopt_compute_args output;
    s=lie_cuda_modelopt_flow_output(r->flow,&output,e);
    if(s!=LIE_OK)return poison(r,s);
    r->output_held=1;
    if(output.rows!=r->warm_next || !output.finish.logits)
        return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt graph warm output differs from window"));
    s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
    if(s!=LIE_OK)return poison(r,s);
    r->output_held=0;
    s=lie_cuda_modelopt_flow_discard(r->flow,e);
    if(s!=LIE_OK)return poison(r,s);
    r->warm_issued=0;
    if(++r->warm_next<=r->warm_rows)goto next_graph;
    if(!r->warm_parity) {r->warm_parity=1;r->warm_next=1;goto next_graph;}
    const lie_cuda_qwen_slot_layout *layout=r->view.state_layout;
    for(uint32_t i=0;i<layout->linear_layers;++i)
        r->view.state->cur[i]=r->warm_cur[i];
    s=lie_cuda_modelopt_resources_retire(r->resources,r->resource_ticket,e);
    if(s!=LIE_OK)return poison(r,s);
    r->resource_held=0;
    r->warm_active=0;r->warm_done=1;*ready=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_graph_warm_release(lie_cuda_modelopt_decode *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!r->warm_done || r->warm_active || r->resource_held ||
       r->phase!=LIE_MODELOPT_DECODE_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt graph warm is not complete");
    r->warm_done=0;r->warm_rows=r->warm_next=r->warm_parity=0;
    return LIE_OK;
}
static lie_status sample_begin(lie_cuda_modelopt_decode *r,lie_error *e) {
    r->starts[0]=0;r->starts[1]=(int32_t)r->rows;r->slot=0;
    lie_cuda_sampling_streams_args a={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,.struct_bytes=sizeof(a),
        .streams=1,.source_rows=r->rows,.single=1,
        .logits=r->output.finish.head.output,
        .guard=r->view.faults->device_result,
        .starts=r->starts,.slots=&r->slot,.positions=r->positions};
    lie_status s=lie_cuda_sampling_streams_begin(r->sampler,&a,&r->sample_ticket,e);
    if(s==LIE_OK)r->phase=LIE_MODELOPT_DECODE_SAMPLE;
    return s;
}
static lie_status commit_sample(lie_cuda_modelopt_decode *r,lie_error *e) {
    lie_status s=lie_cuda_modelopt_flow_output_retire(r->flow,e);
    if(s!=LIE_OK)return s;
    r->output_held=0;
    s=lie_cuda_modelopt_flow_commit(r->flow,r->kept,e);
    if(s==LIE_OK)r->phase=LIE_MODELOPT_DECODE_COMMIT;
    return s;
}
lie_status lie_cuda_modelopt_decode_advance(lie_cuda_modelopt_decode *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || r->phase==LIE_MODELOPT_DECODE_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt decode has no active window");
    *ready=0;
    if(r->phase==LIE_MODELOPT_DECODE_FORWARD) {
        uint32_t complete=0;
        s=lie_cuda_modelopt_flow_advance(r->flow,&complete,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!complete)return LIE_OK;
        s=lie_cuda_modelopt_flow_output(r->flow,&r->output,e);
        if(s!=LIE_OK)return poison(r,s);
        r->output_held=1;
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
        if(!cfg || !r->output.finish.logits ||
           r->output.rows!=r->rows ||
           r->output.finish.head.output.data!=r->view.buffers[0].tensors[LIE_QWB_LOGITS].data)
            return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt decode output differs from owned logits"));
        if(r->reply.grammar) {
            const int32_t root=0,parent=-1;
            s=lie_grammar_constraint_prepare(r->reply.grammar,&root,&parent,1,
                &r->grammar_window,e);
            if(s!=LIE_OK)return poison(r,s);
            s=lie_cuda_grammar_mask_begin(r->reply.mask,
                r->output.finish.head.output,cfg->vocab,0,
                &r->grammar_window,r->view.faults->device_result,e);
            if(s!=LIE_OK)return poison(r,s);
            r->phase=LIE_MODELOPT_DECODE_MASK;return LIE_OK;
        }
        s=sample_begin(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_DECODE_MASK) {
        uint32_t submitted=0;
        s=lie_cuda_grammar_mask_observe(r->reply.mask,&submitted,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!submitted)return LIE_OK;
        s=sample_begin(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_DECODE_SAMPLE) {
        uint32_t complete=0;
        s=lie_cuda_sampling_streams_observe(r->sampler,r->sample_ticket,&complete,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!complete)return LIE_OK;
        s=lie_cuda_sampling_streams_take(r->sampler,r->sample_ticket,
            r->picks,r->rows,e);
        if(s!=LIE_OK)return poison(r,s);
        r->sample_ticket=(lie_cuda_sampling_streams_ticket){0};
        if(r->reply.grammar) {
            s=lie_cuda_grammar_mask_take(r->reply.mask,e);
            if(s!=LIE_OK)return poison(r,s);
        }
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->view.catalogue);
        r->kept=1;
        for(uint32_t i=1;i<r->rows;++i) {
            if(r->picks[i-1]!=r->tokens[i] ||
               (r->stop_eos && eos(cfg,r->picks[i-1])))break;
            ++r->kept;
        }
        r->emitted=r->kept<r->remaining?r->kept:r->remaining;
        if(r->reply.probabilities) {
            s=lie_cuda_logprob_capture_binding(r->reply.capture,r->memory,
                r->completion,cfg->vocab,1,1,r->reply.probabilities,e);
            if(s!=LIE_OK)return poison(r,s);
            s=lie_cuda_logprob_capture_begin(r->reply.capture,
                r->output.finish.head.output,1,r->picks,r->positions,NULL,1,
                r->view.faults->device_result,r->reply.probabilities,e);
            if(s!=LIE_OK)return poison(r,s);
            r->phase=LIE_MODELOPT_DECODE_CAPTURE;return LIE_OK;
        }
        s=commit_sample(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_DECODE_CAPTURE) {
        uint32_t done=0;
        s=lie_cuda_logprob_capture_observe(r->reply.capture,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_logprob_capture_take(r->reply.capture,e);
        if(s!=LIE_OK)return poison(r,s);
        s=commit_sample(r,e);
        if(s!=LIE_OK)return poison(r,s);
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_DECODE_COMMIT) {
        uint32_t complete=0;
        s=lie_cuda_modelopt_flow_advance(r->flow,&complete,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!complete)return LIE_OK;
        if(r->reply.grammar) {
            s=lie_grammar_constraint_advance(r->reply.grammar,r->picks,r->kept,e);
            if(s!=LIE_OK)return poison(r,s);
        }
        ++r->rounds;r->phase=LIE_MODELOPT_DECODE_DONE;
        *ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_DECODE_DONE) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt decode has an invalid phase");
}
lie_status lie_cuda_modelopt_decode_result_get(lie_cuda_modelopt_decode *r,
    lie_cuda_modelopt_decode_result *out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || r->phase!=LIE_MODELOPT_DECODE_DONE || r->borrowed)
        return fail(e,LIE_INVALID,"ModelOpt decode result is absent or borrowed");
    *out=(lie_cuda_modelopt_decode_result){r->rows,r->kept,r->emitted,
        r->start_position,r->picks};r->borrowed=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_release(lie_cuda_modelopt_decode *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_DECODE_DONE)
        return fail(e,LIE_INVALID,"ModelOpt decode has no completed result");
    if(r->resource_held) {
        s=lie_cuda_modelopt_resources_retire(r->resources,r->resource_ticket,e);
        if(s!=LIE_OK)return s;
        r->resource_held=0;
    }
    r->borrowed=0;r->reply=(lie_cuda_modelopt_reply){0};
    r->phase=LIE_MODELOPT_DECODE_IDLE;return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_snapshot(lie_cuda_modelopt_decode *r,
    lie_cuda_modelopt_decode_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt decode snapshot destination");
    lie_cuda_modelopt_graph_state graph={0};
    if(r->graph) {
        s=lie_cuda_modelopt_graph_snapshot(r->graph,&graph,e);
        if(s!=LIE_OK)return s;
    }
    *out=(lie_cuda_modelopt_decode_state){.phase=r->phase,.rows=r->rows,
        .kept=r->kept,.emitted=r->emitted,.borrowed=r->borrowed,
        .failed=r->failed,.rounds=r->rounds,.graphs=r->graph!=NULL,
        .captures=graph.captures,.graph_warmups=graph.eager_warmups,
        .graph_replays=graph.replays,.warm_active=r->warm_active,
        .warm_done=r->warm_done,.warm_rows=r->warm_rows,
        .warm_next=r->warm_next,.warm_parity=r->warm_parity};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_decode_close(lie_cuda_modelopt_decode **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt decode close destination");
    lie_cuda_modelopt_decode *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->borrowed || (!r->failed &&
       (r->phase!=LIE_MODELOPT_DECODE_IDLE || r->warm_active)))
        return fail(e,LIE_INVALID,"ModelOpt decode retains an active result or window");
    if(r->failed && r->sampler) {
        s=lie_cuda_sampling_streams_abort(r->sampler,e);if(s!=LIE_OK)return s;
    }
    if(r->output_held && r->flow) {
        s=lie_cuda_modelopt_flow_output_retire(r->flow,e);if(s!=LIE_OK)return s;
        r->output_held=0;
    }
    if(r->flow) {
        lie_cuda_modelopt_flow_state state;
        s=lie_cuda_modelopt_flow_snapshot(r->flow,&state,e);if(s!=LIE_OK)return s;
        if(state.phase==LIE_MODELOPT_FLOW_AWAIT_COMMIT) {
            s=lie_cuda_modelopt_flow_discard(r->flow,e);if(s!=LIE_OK)return s;
        }
    }
    s=lie_cuda_sampling_streams_close(&r->sampler,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_flow_close(&r->flow,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_graph_close(&r->graph,e);if(s!=LIE_OK)return s;
    if(r->resource_held) {
        s=lie_cuda_modelopt_resources_retire(r->resources,r->resource_ticket,e);
        if(s!=LIE_OK)return s;
        r->resource_held=0;
    }
    free(r->layers);free(r->ids);free(r->positions);
    free(r->tokens);free(r->picks);free(r);*out=NULL;return LIE_OK;
}
