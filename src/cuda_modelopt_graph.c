/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold Graphs._bucket/_capture/forward at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE owns graph lifetimes and CUDA queue/resource policy in C17. */
#include "lie/cuda_modelopt_graph.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    lie_cuda_graph_capture capture;
    uint32_t rows,parity,context;
} graph_entry;
typedef struct {
    uint32_t valid,context;
    const lie_qwen_modelopt_text_weights *catalogue;
    const lie_cuda_modelopt_text_weights *weights;
    const lie_cuda_qwen_slot_view *state;
    const lie_cuda_qwen_buffers_view *buffers;
    const lie_cuda_modelopt_scratch_view *scratch;
    lie_cuda_modelopt_compute_args compute;
    lie_cuda_modelopt_layer_args *layers;
} graph_binding;
struct lie_cuda_modelopt_graph {
    pthread_t owner;int device;
    lie_cuda_modelopt_graph_options options;
    lie_cuda_memory *memory;
    lie_cuda_graph_context *context;
    graph_entry *entries;
    lie_cuda_modelopt_layer_args *layers;
    graph_binding *bindings;
    lie_cuda_modelopt_layer_args *binding_layers;
    uint32_t entry_count,buckets,failed;
    uint64_t captures,eager_warmups,replays,metadata_bytes;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status check(lie_cuda_modelopt_graph *g,uint32_t allow_failed,
    lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing ModelOpt graph owner");
    if(!pthread_equal(g->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt graph belongs to another thread");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess) {
        g->failed=1;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt graph CUDA device");
    }
    if(device!=g->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt graph belongs to another CUDA device");
    if(!allow_failed && g->failed)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt graph is poisoned");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_graph_bucket(uint32_t capacity,uint32_t end,
    uint32_t *bucket,lie_error *e) {
    if(!capacity || !end || end>capacity || !bucket)
        return fail(e,LIE_INVALID,"Invalid ModelOpt graph context bucket");
    uint64_t bound=8192;
    while(bound<end)bound*=2;
    *bucket=bound>capacity?capacity:(uint32_t)bound;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_graph_create(lie_cuda_memory *memory,
    const lie_cuda_modelopt_graph_options *o,
    lie_cuda_modelopt_graph **out,lie_error *e) {
    if(!memory || !o || !out || *out || !o->max_rows ||
       o->max_rows>65535 || !o->capacity || o->capacity>INT32_MAX ||
       !o->layers || o->layers>LIE_QWEN_MLX_LAYERS)
        return fail(e,LIE_INVALID,"Invalid ModelOpt graph geometry");
    uint32_t buckets=1;
    for(uint64_t bound=8192;bound<o->capacity;bound*=2)++buckets;
    uint64_t count=(uint64_t)2*buckets*o->max_rows;
    uint64_t binding_count=(uint64_t)2*o->max_rows;
    uint64_t descriptors=binding_count*o->layers;
    uint64_t bytes=sizeof(lie_cuda_modelopt_graph)+
        count*sizeof(graph_entry)+(uint64_t)o->layers*sizeof(lie_cuda_modelopt_layer_args)+
        binding_count*sizeof(graph_binding)+
        descriptors*sizeof(lie_cuda_modelopt_layer_args)+
        lie_cuda_graph_context_storage();
    if(count>UINT32_MAX || bytes>SIZE_MAX || bytes>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt graph metadata exceeds budget");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt graph CUDA device");
    lie_cuda_modelopt_graph *g=calloc(1,sizeof(*g));
    if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt graph owner");
    *out=g;g->owner=pthread_self();g->device=device;g->memory=memory;
    g->options=*o;g->entry_count=(uint32_t)count;g->buckets=buckets;
    g->metadata_bytes=bytes;g->failed=1;
    g->entries=calloc((size_t)count,sizeof(*g->entries));
    g->layers=calloc(o->layers,sizeof(*g->layers));
    g->bindings=calloc((size_t)binding_count,sizeof(*g->bindings));
    g->binding_layers=calloc((size_t)descriptors,sizeof(*g->binding_layers));
    if(!g->entries || !g->layers || !g->bindings || !g->binding_layers)
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt graph key table");
    for(uint32_t i=0;i<(uint32_t)binding_count;++i)
        g->bindings[i].layers=g->binding_layers+(size_t)i*o->layers;
    lie_status s=lie_cuda_graph_context_create(memory,
        lie_cuda_graph_context_storage(),&g->context,e);
    if(s!=LIE_OK)return s;
    g->failed=0;return LIE_OK;
}
static lie_status entry(lie_cuda_modelopt_graph *g,
    const lie_cuda_modelopt_serial_bind *bind,graph_entry **out,lie_error *e) {
    if(!bind || !bind->state_layout || !bind->state || !bind->cur ||
       !bind->buffers || !bind->scratch || !bind->buffers->layout ||
       bind->buffers->layout->options.prefill ||
       !bind->rows || bind->rows>g->options.max_rows ||
       bind->position>g->options.capacity ||
       bind->rows>g->options.capacity-bind->position ||
       bind->state_layout->linear_layers>LIE_QWEN_MLX_LAYERS)
        return fail(e,LIE_INVALID,"Invalid ModelOpt graph decode segment");
    uint32_t context;
    lie_status s=lie_cuda_modelopt_graph_bucket(g->options.capacity,
        bind->position+bind->rows,&context,e);
    if(s!=LIE_OK)return s;
    if(bind->context!=context)
        return fail(e,LIE_INVALID,"ModelOpt graph attention context differs from key");
    uint32_t parity=0;
    if(bind->state_layout->linear_layers) {
        parity=bind->cur[0];
        if(parity>1)return fail(e,LIE_INVALID,"ModelOpt graph GDN parity is invalid");
        for(uint32_t i=1;i<bind->state_layout->linear_layers;++i)
            if(bind->cur[i]!=parity)
                return fail(e,LIE_INVALID,"ModelOpt graph GDN layers are out of step");
    }
    uint32_t bucket=0;
    for(uint64_t bound=8192;bound<context;bound*=2)++bucket;
    uint64_t at=((uint64_t)parity*g->buckets+bucket)*g->options.max_rows+
        bind->rows-1;
    if(at>=g->entry_count)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt graph key exceeds table");
    graph_entry *q=g->entries+at;
    if(q->capture.owner) {
        if(!q->capture.finished || q->rows!=bind->rows ||
           q->parity!=parity || q->context!=context)
            return fail(e,LIE_BACKEND_FAILED,"ModelOpt graph key retains an incomplete capture");
    } else {q->rows=bind->rows;q->parity=parity;q->context=context;}
    *out=q;return LIE_OK;
}
static graph_binding *binding(lie_cuda_modelopt_graph *g,
    const graph_entry *q) {
    return g->bindings+(size_t)q->parity*g->options.max_rows+q->rows-1;
}
lie_status lie_cuda_modelopt_graph_bind(lie_cuda_modelopt_graph *g,
    const lie_qwen_modelopt_text_weights *catalogue,
    const lie_cuda_modelopt_text_weights *weights,
    const lie_cuda_modelopt_serial_bind *bind,
    lie_cuda_modelopt_layer_args *layers,uint32_t layer_capacity,
    lie_cuda_modelopt_compute_args *out,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;
    if(!catalogue || !weights || !bind || !layers || !out)
        return fail(e,LIE_INVALID,"Invalid ModelOpt graph binding operands");
    graph_entry *q=NULL;s=entry(g,bind,&q,e);if(s!=LIE_OK)return s;
    graph_binding *b=binding(g,q);
    if(q->capture.finished && b->valid && b->context==q->context &&
       b->catalogue==catalogue && b->weights==weights &&
       b->state==bind->state && b->buffers==bind->buffers &&
       b->scratch==bind->scratch) {
        *out=b->compute;return LIE_OK;
    }
    return lie_cuda_modelopt_bind_serial_compute(catalogue,weights,bind,
        layers,layer_capacity,out,e);
}
lie_status lie_cuda_modelopt_graph_forward(lie_cuda_modelopt_graph *g,
    const lie_qwen_modelopt_text_weights *catalogue,
    const lie_cuda_modelopt_text_weights *weights,
    const lie_cuda_modelopt_serial_bind *bind,
    const lie_cuda_modelopt_compute_args *compute,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;
    if(!catalogue || !weights || !compute || !bind ||
       !bind->buffers || !bind->scratch ||
       compute->catalogue!=catalogue || compute->weights!=weights ||
       compute->rows!=bind->rows ||
       bind->buffers->stream!=bind->scratch->stream)
        return fail(e,LIE_INVALID,"Invalid ModelOpt graph forward binding");
    graph_entry *q=NULL;s=entry(g,bind,&q,e);if(s!=LIE_OK)return s;
    if(!q->capture.finished) {
        if(g->captures==UINT64_MAX || g->eager_warmups==UINT64_MAX)
            return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt graph capture counters exhausted");
        s=lie_cuda_modelopt_compute_enqueue(compute,e);
        if(s!=LIE_OK) {g->failed=1;return s;}
        ++g->eager_warmups;
        void *capture_stream=NULL;
        s=lie_cuda_graph_capture_begin(g->context,&q->capture,
            &capture_stream,e);
        if(s!=LIE_OK) {g->failed=1;return s;}
        lie_cuda_qwen_buffers_view buffer=*bind->buffers;
        lie_cuda_modelopt_scratch_view scratch=*bind->scratch;
        buffer.stream=capture_stream;scratch.stream=capture_stream;
        lie_cuda_modelopt_serial_bind captured=*bind;
        captured.buffers=&buffer;captured.scratch=&scratch;
        lie_cuda_modelopt_compute_args body;
        s=lie_cuda_modelopt_bind_serial_compute(catalogue,weights,
            &captured,g->layers,g->options.layers,&body,e);
        if(s==LIE_OK)s=lie_cuda_modelopt_compute_enqueue(&body,e);
        lie_error body_error={0};if(s!=LIE_OK && e)body_error=*e;
        lie_status ended=lie_cuda_graph_capture_end(g->context,&q->capture,e);
        if(s!=LIE_OK) {
            if(e)*e=body_error;
            g->failed=1;return s;
        }
        if(ended!=LIE_OK) {g->failed=1;return ended;}
        s=lie_cuda_graph_capture_finish(g->context,&q->capture,e);
        if(s!=LIE_OK) {g->failed=1;return s;}
        ++g->captures;
    }
    if(g->replays==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt graph replay counter exhausted");
    if(compute->layer_count!=g->options.layers || !compute->layer)
        return fail(e,LIE_INVALID,
            "ModelOpt graph received an incomplete layer binding");
    s=lie_cuda_graph_capture_launch(g->context,&q->capture,
        bind->buffers->stream,e);
    if(s!=LIE_OK) {g->failed=1;return s;}
    graph_binding *b=binding(g,q);
    if(compute->layer!=b->layers)
        memcpy(b->layers,compute->layer,
            (size_t)g->options.layers*sizeof(*b->layers));
    b->compute=*compute;b->compute.layer=b->layers;
    b->catalogue=catalogue;b->weights=weights;
    b->state=bind->state;b->buffers=bind->buffers;
    b->scratch=bind->scratch;b->context=q->context;b->valid=1;
    ++g->replays;return LIE_OK;
}
lie_status lie_cuda_modelopt_graph_snapshot(lie_cuda_modelopt_graph *g,
    lie_cuda_modelopt_graph_state *out,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt graph snapshot output");
    *out=(lie_cuda_modelopt_graph_state){g->entry_count,g->captures,
        g->eager_warmups,g->replays,g->metadata_bytes};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_graph_close(lie_cuda_modelopt_graph **out,
    lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt graph close destination");
    lie_cuda_modelopt_graph *g=*out;if(!g)return LIE_OK;
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(g->context) {
        s=lie_cuda_graph_context_abort(g->context,e);if(s!=LIE_OK)return s;
        for(uint32_t i=0;i<g->entry_count;++i) {
            s=lie_cuda_graph_capture_close(g->context,&g->entries[i].capture,e);
            if(s!=LIE_OK)return s;
        }
        s=lie_cuda_graph_context_close(&g->context,e);if(s!=LIE_OK)return s;
    }
    free(g->binding_layers);free(g->bindings);
    free(g->layers);free(g->entries);free(g);*out=NULL;
    return LIE_OK;
}
