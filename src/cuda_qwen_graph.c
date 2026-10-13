/* SPDX-License-Identifier: MIT */
/* Stage/buffer flow follows TensorFold v0.6.1 forward.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; independent C17 ownership.
 * Existing numerical provenance/licenses are retained in third_party/. */
#include "cuda_qwen_graph_internal.h"
#include "cuda_qwen_cycle_internal.h"
#include "lie/cuda_qwen_cycle.h"
#include "lie/cuda_cache_extent.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_qwen_graph {
    pthread_t owner;int device,failed,pinned;
    lie_cuda_qwen_weights *weights;const lie_qwen_model_weights *host;const lie_qwen_mlx_config *c;
    lie_cuda_qwen_graph_options options;lie_cuda_qwen_graph_sizes sizes;
    lie_cuda_qwen_graph_hc_status hc_status;cudaStream_t preparation_stream;
    lie_cuda_hc_write_norm_qualification write_norm;uint64_t write_norm_submissions;
    void *arena;lie_cuda_span h[2],pss,flags[2],logits,working;
    lie_cuda_gdn_launch gdn_launch;lie_cuda_expert_launch expert_launch;
    lie_cuda_qwen_state *state;lie_cuda_qwen_state_ticket ticket;lie_cuda_qwen_state_view view;
    uint32_t rows,mode,head_mode,layer,ple,embedded,flagbank,sealed,head_done,pending_active,original,linear;
    lie_cuda_hc_writeback_args pending;
    uint32_t multi_enabled,multi_active,tables_queued,position,cache_capacity,actual_capacity;
    lie_qwen_graph_table_sizes table_sizes;lie_qwen_graph_tables tables;
    void *table_pinned;lie_cuda_span table_ints,table_pointers;
    lie_cuda_memory *memory;void *memory_stream;
    lie_kernel_setup *kernel_setup;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
size_t lie_cuda_qwen_graph_storage(void) { return sizeof(lie_cuda_qwen_graph); }
static lie_status borrow_failed(lie_cuda_qwen_graph *g,lie_error *e) {
    g->failed=1;return fail(e,LIE_BACKEND_FAILED,"Cannot borrow pinned Qwen graph weights");
}
static lie_status cuda_result(lie_cuda_qwen_graph *g,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    g->failed=1;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA graph operation failed: %s",cudaGetErrorString(ce));
    return LIE_BACKEND_FAILED;
}
static lie_status check(lie_cuda_qwen_graph *g,int allow_failed,lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing Qwen graph");
    if(!pthread_equal(g->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Qwen graph belongs to another thread");
    int device;lie_status r=cuda_result(g,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=g->device)return fail(e,LIE_WRONG_OWNER,"Qwen graph belongs to another device");
    if(g->failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"Qwen graph is poisoned");
    return LIE_OK;
}
static int geometry(const lie_qwen_mlx_config *a,const lie_qwen_mlx_config *b) {
#define SAME(x) if(a->x!=b->x)return 0
    SAME(hidden);SAME(layers);SAME(vocab);SAME(hc_streams);SAME(key_heads);SAME(value_heads);SAME(key_dim);SAME(value_dim);SAME(conv_kernel);
    SAME(heads);SAME(kv_heads);SAME(head_dim);SAME(rotary_dim);SAME(index_heads);SAME(index_kv_heads);SAME(index_dim);SAME(index_budget);SAME(index_ratio);
    SAME(ple_count);SAME(ple_kernel);SAME(ngram_size);SAME(ple_eos);
#undef SAME
    for(unsigned i=0;i<a->layers;++i)if(a->layer_types[i]!=b->layer_types[i])return 0;
    for(unsigned i=0;i<a->ple_count;++i)if(a->ple_layers[i]!=b->ple_layers[i])return 0;
    return 1;
}
static lie_status retire_preparation(lie_cuda_qwen_graph *g,lie_error *e) {
    if(!g->preparation_stream)return LIE_OK;
    lie_status s=cuda_result(g,cudaStreamSynchronize(g->preparation_stream),e);if(s!=LIE_OK)return s;
    if(!g->memory) { s=cuda_result(g,cudaStreamDestroy(g->preparation_stream),e);if(s!=LIE_OK)return s; }
    g->preparation_stream=NULL;return LIE_OK;
}
static lie_status prepare_hc(lie_cuda_qwen_graph *g,lie_error *e) {
    if(g->options.max_rows<=16)return LIE_OK;
    int major,minor,sms=0,threads=0;lie_status s;
    if(g->memory)g->preparation_stream=g->memory_stream;
#define ATTRIBUTE(out,kind) do { s=cuda_result(g,cudaDeviceGetAttribute(&(out),(kind),g->device),e);if(s!=LIE_OK)return s; } while(0)
    ATTRIBUTE(major,cudaDevAttrComputeCapabilityMajor);ATTRIBUTE(minor,cudaDevAttrComputeCapabilityMinor);
    if(major==12 && minor==1) {
        ATTRIBUTE(sms,cudaDevAttrMultiProcessorCount);ATTRIBUTE(threads,cudaDevAttrMaxThreadsPerMultiProcessor);
        if(!g->memory) { s=cuda_result(g,cudaStreamCreateWithFlags(&g->preparation_stream,cudaStreamNonBlocking),e);if(s!=LIE_OK)return s; }
    }
#undef ATTRIBUTE
    s=lie_cuda_hc_write_norm_prepare(g->device,major,minor,(uint32_t)sms,(uint32_t)threads,g->preparation_stream,g->working,&g->write_norm,e);
    if(s!=LIE_OK)return s;
    if(g->options.max_rows>=512 && g->c->hidden==2560 && g->c->hc_streams==4 && g->c->hc_lowrank==320) {
        s=lie_cuda_hc_upmix_prepare(g->device,major,minor,(uint32_t)sms,(uint32_t)threads,g->preparation_stream,g->working,&g->hc_status.upmix,e);
        if(s!=LIE_OK)return s;
    }
    return retire_preparation(g,e);
}
lie_status lie_cuda_qwen_graph_hc_snapshot(lie_cuda_qwen_graph *g,lie_cuda_qwen_graph_hc_status *out,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing graph HC observation destination");
    *out=g->hc_status;return LIE_OK;
}
lie_status lie_cuda_qwen_graph_write_norm_snapshot(lie_cuda_qwen_graph *g,lie_cuda_hc_write_norm_qualification *q,uint64_t *count,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(!q || !count)return fail(e,LIE_INVALID,"Missing write/norm observation destination");
    *q=g->write_norm;*count=g->write_norm_submissions;return LIE_OK;
}
static lie_cuda_hc_prompt_profile prompt_profile(lie_cuda_qwen_graph *g,const lie_cuda_hc_args *a,const lie_cuda_qwen_hc_weights *w) {
    lie_cuda_hc_prompt_profile p={.abi_version=1,.struct_bytes=sizeof(p)};
    if(g->hc_status.upmix.passed && lie_cuda_hc_prompt_eligible(a)) {
        p.upmix=1;p.words=w->up_tiled.words;p.scales=w->up_tiled.scales;p.biases=w->up_tiled.biases;
    }
    return p;
}
static lie_status create(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t multi,uint32_t reserve,uint64_t pinned_budget,lie_cuda_memory *memory,
    lie_cuda_qwen_graph **out,lie_error *e) {
    if(!o || !out || *out)return fail(e,LIE_INVALID,"Invalid Qwen graph destination");
    lie_cuda_qwen_weight_state status;lie_status r=lie_cuda_qwen_weights_snapshot(w,&status,e);if(r!=LIE_OK)return r;
    if(!status.ready || status.failed)return fail(e,LIE_INVALID,"Qwen graph requires every text weight group resident");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(w);lie_cuda_qwen_graph_sizes sizes;
    uint64_t pinned_bytes=0;
    if(multi) {
        lie_cuda_qwen_graph_multi_sizes z;r=multi==2?lie_cuda_qwen_graph_multi_storage_plan_reserved(host,o,reserve,&z,e):lie_cuda_qwen_graph_multi_plan_reserved(host,o,reserve,&z,e);if(r!=LIE_OK)return r;
        sizes=z.graph;pinned_bytes=z.pinned_bytes;
    } else { r=lie_cuda_qwen_graph_plan(host,o,&sizes,e);if(r!=LIE_OK)return r; }
    if(sizes.device_bytes>o->device_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Qwen graph exceeds workspace budget");
    if(pinned_bytes>pinned_budget)return fail(e,LIE_RESOURCE_LIMIT,"Qwen graph exceeds pinned table budget");
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine Qwen graph device");
    lie_cuda_qwen_graph *g=calloc(1,sizeof(*g));if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen graph metadata");
    g->owner=pthread_self();g->device=device;g->weights=w;g->host=host;g->c=lie_qwen_model_weights_config(host);g->options=*o;g->sizes=sizes;g->failed=1;*out=g;
    g->options.logits_rows=o->logits_rows?o->logits_rows:o->max_rows;
    g->multi_enabled=multi;
    lie_cache_extent extent;r=lie_cache_extent_plan(o->capacity,reserve,0,4,&extent,e);if(r!=LIE_OK)return r;g->cache_capacity=extent.physical_positions;
    if(multi) { r=multi==2?lie_qwen_graph_tables_storage_plan(g->c,o,&g->table_sizes,e):lie_qwen_graph_tables_plan(g->c,o,&g->table_sizes,e);if(r!=LIE_OK)return r; }
    r=lie_cuda_qwen_weights_pin(w,e);if(r!=LIE_OK)return r;g->pinned=1;
    if(memory) { r=lie_cuda_memory_pin(memory,&g->memory_stream,e);if(r!=LIE_OK)return r;g->memory=memory;
        r=lie_cuda_memory_kernel_setup(memory,&g->kernel_setup,e);if(r!=LIE_OK)return r; }
    r=lie_cuda_gdn_prepare(&g->gdn_launch,e);if(r!=LIE_OK)return r;r=lie_cuda_experts_prepare_shared(g->kernel_setup,&g->expert_launch,e);if(r!=LIE_OK)return r;
    r=memory?lie_cuda_memory_allocate(memory,sizes.device_bytes,&g->arena,e):cuda_result(g,cudaMalloc(&g->arena,(size_t)sizes.device_bytes),e);if(r!=LIE_OK)return r;
    lie_qwen_graph_arena a={g->arena,0,sizes.device_bytes,0};uint64_t h=(uint64_t)o->max_rows*g->c->hidden*g->c->hc_streams*2,pss=(uint64_t)o->max_rows*(g->c->hidden/256)*g->c->hc_streams*4;
    g->h[0]=lie_qwen_graph_reserve(&a,h);g->h[1]=lie_qwen_graph_reserve(&a,h);g->pss=lie_qwen_graph_reserve(&a,pss);
    g->flags[0]=lie_qwen_graph_reserve(&a,4);g->flags[1]=lie_qwen_graph_reserve(&a,4);g->logits=lie_qwen_graph_reserve(&a,sizes.logits_bytes);g->working=lie_qwen_graph_reserve(&a,sizes.working_bytes);
    if(multi) {
        g->table_ints=lie_qwen_graph_reserve(&a,g->table_sizes.ints_bytes);
        g->table_pointers=lie_qwen_graph_reserve(&a,g->table_sizes.pointers_bytes);
    }
    if(a.failed || a.used!=sizes.device_bytes)return fail(e,LIE_INVALID,"Qwen graph workspace differs from plan");
    if(pinned_bytes) { r=cuda_result(g,cudaMallocHost(&g->table_pinned,(size_t)pinned_bytes),e);if(r!=LIE_OK)return r; }
    r=prepare_hc(g,e);if(r!=LIE_OK)return r;
    g->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_graph_create(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph **out,lie_error *e) {
    return create(w,o,0,0,0,NULL,out,e);
}
lie_status lie_cuda_qwen_graph_multi_create(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint64_t pinned_budget,lie_cuda_qwen_graph **out,lie_error *e) {
    return create(w,o,1,0,pinned_budget,NULL,out,e);
}
lie_status lie_cuda_qwen_graph_multi_create_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pinned_budget,lie_cuda_qwen_graph **out,lie_error *e) {
    return create(w,o,1,reserve,pinned_budget,NULL,out,e);
}
lie_status lie_cuda_qwen_graph_multi_storage_create_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pinned_budget,lie_cuda_qwen_graph **out,lie_error *e) {
    return create(w,o,2,reserve,pinned_budget,NULL,out,e);
}
lie_status lie_cuda_qwen_graph_multi_storage_create_shared_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pinned_budget,lie_cuda_memory *memory,lie_cuda_qwen_graph **out,lie_error *e) {
    if(!memory)return fail(e,LIE_INVALID,"Missing shared CUDA graph memory");
    return create(w,o,2,reserve,pinned_budget,memory,out,e);
}
lie_status lie_cuda_qwen_graph_begin(lie_cuda_qwen_graph *g,lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t mode,uint32_t head,lie_error *e) {
    lie_status r=check(g,0,e);if(r!=LIE_OK)return r;
    if(g->state || mode>1 || head>LIE_QWEN_HEAD_NONE || (head==LIE_QWEN_HEAD_NONE && mode!=1) || t.owner!=s)return fail(e,LIE_INVALID,"Qwen graph cannot attach this transaction");
    lie_cuda_qwen_state_status status;r=lie_cuda_qwen_state_snapshot(s,&status,e);if(r!=LIE_OK)return r;
    if(status.phase!=LIE_QWEN_STATE_ACTIVE || !t.generation || t.generation!=status.generation || status.rows>g->options.max_rows)return fail(e,LIE_INVALID,"Qwen graph requires an active matching window");
    if(head==LIE_QWEN_HEAD_ALL && status.rows>g->options.logits_rows)return fail(e,LIE_INVALID,"Qwen graph window exceeds logits capacity");
    const lie_qwen_mlx_config *c;const lie_cuda_qwen_state_options *o;r=lie_cuda_qwen_state_configuration(s,&c,&o,e);if(r!=LIE_OK)return r;
    if(!geometry(g->c,c) || o->capacity!=g->options.capacity || o->kv_bits!=g->options.kv_bits || o->rope_axes)return fail(e,LIE_INVALID,"Qwen graph and text state geometry differ");
    uint32_t capacity;r=lie_cuda_qwen_state_cache_capacity(s,&capacity,e);if(r!=LIE_OK)return r;
    if(!capacity || capacity>g->cache_capacity || (g->multi_enabled!=2 && capacity!=g->cache_capacity) ||
       status.position>o->capacity || status.rows>o->capacity-status.position || status.position>capacity || status.rows>capacity-status.position)
        return fail(e,LIE_INVALID,"Qwen graph and state cache extent differ");
    if(g->multi_enabled==2) {
        lie_cuda_qwen_cache_status z;r=lie_cuda_qwen_state_cache_snapshot(s,&z,e);if(r!=LIE_OK)return r;
        if(z.limit!=g->cache_capacity || z.capacity!=capacity)return fail(e,LIE_INVALID,"Qwen graph and state cache limit differ");
    }
    lie_cuda_qwen_state_view v;r=lie_cuda_qwen_state_borrow(s,&v,e);if(r!=LIE_OK)return r;
    if(g->memory && v.stream!=g->memory_stream)return fail(e,LIE_INVALID,"Shared Qwen graph and state queues differ");
    if(g->multi_enabled && !mode && g->table_sizes.layers) {
        lie_cuda_qwen_graph_options physical=g->options;physical.capacity=g->cache_capacity;
        r=g->multi_enabled==2?lie_qwen_graph_tables_storage_prepare(g->c,&physical,capacity,&v,status.position,status.rows,&g->table_sizes,
            g->table_pinned,g->table_ints,g->table_pointers,&g->tables,e):
            lie_qwen_graph_tables_prepare(g->c,&physical,&v,status.position,status.rows,&g->table_sizes,
            g->table_pinned,g->table_ints,g->table_pointers,&g->tables,e);if(r!=LIE_OK)return r;
    }
    uint32_t original=0;r=lie_cuda_qwen_cycle_begin(s,t,mode,&original,e);if(r!=LIE_OK)return r;
    if(g->multi_enabled==2 && !original)return fail(e,LIE_INVALID,"Dynamic cache graph requires the original cycle state");
    r=lie_cuda_qwen_state_hold(s,e);if(r!=LIE_OK)return r;
    g->state=s;g->ticket=t;g->view=v;g->rows=status.rows;g->position=status.position;g->mode=mode;g->head_mode=head;g->original=original;
    g->actual_capacity=capacity;
    g->multi_active=original && !mode && g->table_sizes.layers?g->multi_enabled:0;g->tables_queued=0;
    g->linear=0;g->layer=g->ple=g->embedded=g->flagbank=g->sealed=g->head_done=g->pending_active=0;g->pending=(lie_cuda_hc_writeback_args){0};return LIE_OK;
}
static lie_qwen_graph_build build(lie_cuda_qwen_graph *g,uint32_t position) {
    return (lie_qwen_graph_build){.host=g->host,.c=g->c,.rows=g->rows,.mode=g->mode,.capacity=g->cache_capacity,.context=position+g->rows,.bits=g->options.kv_bits,.stream=g->view.stream,
        .gdn_launch=g->gdn_launch,.expert_launch=g->expert_launch,.state=g->view,.deferred=1,.original=g->original,.multi=g->multi_active,.input=g->h[0],.output=g->h[0],.pss=g->pss,.upstream=g->flags[g->flagbank],.status=g->flags[1-g->flagbank],.logits=g->logits,
        .arena={g->working.data,0,g->working.bytes,0},.kernel_setup=g->kernel_setup};
}
/* An explicit PLE/final boundary consumes the preceding MoE before any arena
 * operand is overwritten. The stream owns every asynchronous loan until state
 * completion, even when submission fails or cancellation discards metadata. */
static lie_status flush_pending(lie_cuda_qwen_graph *g,lie_cuda_span residual,lie_error *e) {
    if(!g->pending_active)return fail(e,LIE_INVALID,"Qwen graph has no pending boundary branch");
    lie_cuda_hc_writeback_args w=g->pending;w.h=w.hout=residual;w.pss=g->pss;
    lie_status s=lie_cuda_hc_writeback_guard_enqueue(&w,g->flags[g->flagbank],e);
    if(s==LIE_OK) { g->pending_active=0;g->pending=(lie_cuda_hc_writeback_args){0}; }return s;
}
static lie_status seal(lie_cuda_qwen_graph *g,lie_cuda_span status,lie_error *e) {
    lie_status r=lie_cuda_qwen_state_seal(g->state,g->ticket,status,e);if(r==LIE_OK)g->sealed=1;else g->failed=1;return r;
}
lie_status lie_cuda_qwen_graph_abort(lie_cuda_qwen_graph *g,lie_error *e) {
    lie_status r=check(g,1,e);if(r!=LIE_OK)return r;if(!g->state)return fail(e,LIE_INVALID,"Qwen graph has no transaction");
    r=lie_cuda_qwen_state_cancel(g->state,g->ticket,e);if(r!=LIE_OK)return r;
    return g->sealed?LIE_OK:seal(g,(lie_cuda_span){0},e);
}
lie_status lie_cuda_qwen_graph_step(lie_cuda_qwen_graph *g,const void *host,size_t bytes,lie_cuda_qwen_graph_next *next,lie_error *e) {
    lie_status r=check(g,0,e);if(r!=LIE_OK)return r;
    if(!g->state || g->sealed || !next || (!host && bytes))return fail(e,LIE_INVALID,"Qwen graph cannot advance");
    lie_cuda_qwen_state_status status;r=lie_cuda_qwen_state_snapshot(g->state,&status,e);if(r!=LIE_OK)return r;
    if(status.phase!=LIE_QWEN_STATE_ACTIVE || status.generation!=g->ticket.generation || status.rows!=g->rows || status.current!=g->view.current || status.position!=g->position)return fail(e,LIE_INVALID,"Qwen graph transaction changed externally");
    if(status.cancelled) { r=seal(g,(lie_cuda_span){0},e);if(r==LIE_OK)*next=(lie_cuda_qwen_graph_next){LIE_QWEN_GRAPH_SEALED,g->layer,g->ple,0};return r; }
    int ple=g->embedded && g->ple<g->c->ple_count && g->c->ple_layers[g->ple]==g->layer;
    if(host && !ple)return fail(e,LIE_INVALID,"PLE rows supplied at a different graph stage");
    lie_qwen_graph_build b=build(g,status.position);
    if(!g->embedded) {
        if(g->multi_active && !g->tables_queued) {
            uint64_t bytes=g->tables.info.i32_bytes+(g->multi_enabled==2?4:0);
            r=cuda_result(g,cudaMemcpyAsync(g->table_ints.data,g->table_pinned,(size_t)bytes,cudaMemcpyHostToDevice,b.stream),e);
            if(r!=LIE_OK)goto failed;
            r=cuda_result(g,cudaMemcpyAsync(g->table_pointers.data,(char*)g->table_pinned+g->table_sizes.pointers_offset,
                (size_t)g->tables.info.i64_bytes,cudaMemcpyHostToDevice,b.stream),e);if(r!=LIE_OK)goto failed;
            g->tables_queued=1;
        }
        const lie_cuda_qwen_global_weights *w=lie_cuda_qwen_weights_global(g->weights);if(!w)return borrow_failed(g,e);
        lie_cuda_embedding_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=g->rows,.vocab=g->c->vocab,.dims=g->c->hidden,.copies=g->c->hc_streams,.stream=b.stream,
            .ids=g->view.ids,.words=w->embedding.words,.scales=w->embedding.scales,.biases=w->embedding.biases,.output=g->h[0],.status=g->flags[0]};
        r=lie_cuda_embedding_enqueue(&a,e);if(r!=LIE_OK)goto failed;g->embedded=1;
    } else if(ple) {
        const lie_cuda_qwen_ple_weights *w=lie_cuda_qwen_weights_ple(g->weights,g->ple);if(!w)return borrow_failed(g,e);
        lie_cuda_ple_args a;lie_cuda_span raw;lie_affine4_layout layout;r=lie_qwen_graph_ple(&b,g->ple,w,&a,&raw,&layout,e);if(r!=LIE_OK)goto failed;
        if(!host) { *next=(lie_cuda_qwen_graph_next){LIE_QWEN_GRAPH_PLE,g->layer,g->ple,layout.bytes};return LIE_OK; }
        if(bytes!=layout.bytes)return fail(e,LIE_INVALID,"PLE graph input size differs from gathered layout");
        lie_cuda_span tail=g->view.ple[g->ple].tail[1-g->view.current];r=lie_cuda_ple_inplace_prefix_validate(&a,g->rows,tail,e);if(r!=LIE_OK)goto failed;
        if(g->pending_active) { r=flush_pending(g,g->h[0],e);if(r!=LIE_OK)goto failed; }
        r=cuda_result(g,cudaMemcpyAsync(raw.data,host,bytes,cudaMemcpyHostToDevice,b.stream),e);if(r!=LIE_OK)goto failed;
        r=lie_cuda_ple_inplace_enqueue(&a,e);if(r!=LIE_OK)goto failed;r=lie_cuda_ple_inplace_prefix_enqueue(&a,g->rows,tail,e);if(r!=LIE_OK)goto failed;
        ++g->ple;g->flagbank^=1;
    } else if(g->layer<g->c->layers) {
        const lie_cuda_qwen_layer_weights *w=lie_cuda_qwen_weights_layer(g->weights,g->layer);if(!w)return borrow_failed(g,e);
        lie_cuda_hc_prompt_profile profiles[2];lie_cuda_hc_writeback_args pending={0};
        const lie_cuda_hc_writeback_args *incoming=g->pending_active?&g->pending:NULL;
        if(g->c->layer_types[g->layer]==LIE_QWEN_LINEAR) {
            if(g->original && !g->mode) {
                const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(g->host,g->layer);
                lie_cuda_gdn_cycle_weights weights={
                    lie_cuda_qwen_branch_parameter(&w->branch,0,h->gdn_layout.conv_offset,(uint64_t)(2u*g->c->key_heads+g->c->value_heads)*128u*4u*2u),
                    lie_cuda_qwen_branch_parameter(&w->branch,1,h->gdn_layout.a_log_offset,(uint64_t)g->c->value_heads*4u),
                    lie_cuda_qwen_branch_parameter(&w->branch,2,h->gdn_layout.dt_bias_offset,(uint64_t)g->c->value_heads*4u),
                    lie_cuda_qwen_branch_parameter(&w->branch,3,h->gdn_layout.norm_offset,128u*2u),(float)g->c->rms_epsilon,LIE_GDN_TENSORFOLD};
                lie_cuda_gdn_round_args round;r=lie_cuda_qwen_cycle_layer(g->state,g->ticket,g->linear,&weights,&round,e);if(r!=LIE_OK)goto failed;
                lie_cuda_linear_cycle_args a;r=lie_qwen_graph_linear_cycle(&b,g->layer,w,&round,&a,e);if(r!=LIE_OK)goto failed;
                profiles[0]=prompt_profile(g,&a.attention_hc,&w->hc[0]);profiles[1]=prompt_profile(g,&a.mlp_hc,&w->hc[1]);
                lie_cuda_gdn_cycle *cycle;lie_pending_rows_ticket ticket;
                r=lie_qwen_cycle_binding(g->state,g->ticket,&cycle,&ticket,e);if(r!=LIE_OK)goto failed;
                r=lie_cuda_linear_cycle_enqueue(&a,cycle,ticket,g->linear,incoming,profiles,0,b.upstream,&pending,e);
                if(r==LIE_OK)++g->linear;
            } else {
            lie_cuda_linear_layer_args a;r=lie_qwen_graph_linear(&b,g->layer,w,&a,e);if(r!=LIE_OK)goto failed;
            profiles[0]=prompt_profile(g,&a.attention_hc,&w->hc[0]);profiles[1]=prompt_profile(g,&a.mlp_hc,&w->hc[1]);
            int fused=g->write_norm.passed && lie_cuda_hc_write_norm_prompt_eligible(&a.attention_hc);
            r=lie_cuda_linear_layer_deferred_enqueue(&a,incoming,profiles,(uint32_t)fused,b.upstream,&pending,e);
            if(r==LIE_OK && fused)g->write_norm_submissions+=2;
            }
        } else {
            lie_cuda_attn_layer_args a;r=lie_qwen_graph_attention(&b,g->layer,w,&a,e);if(r!=LIE_OK)goto failed;
            if(g->multi_active) {
                profiles[0]=profiles[1]=(lie_cuda_hc_prompt_profile){.abi_version=1,.struct_bytes=sizeof(profiles[0])};
            } else {
                profiles[0]=prompt_profile(g,&a.attention_hc,&w->hc[0]);profiles[1]=prompt_profile(g,&a.mlp_hc,&w->hc[1]);
            }
            int fused=!g->multi_active && g->write_norm.passed && lie_cuda_hc_write_norm_prompt_eligible(&a.attention_hc);
            r=g->multi_active==2?lie_cuda_attn_layer_deferred_multi_storage_enqueue(&a,&g->tables.storage_bindings[g->layer],incoming,profiles,0,b.upstream,&pending,e):
                g->multi_active?lie_cuda_attn_layer_deferred_multi_enqueue(&a,&g->tables.bindings[g->layer],incoming,profiles,0,b.upstream,&pending,e):
                g->original && g->mode?lie_cuda_attn_layer_deferred_prefill_storage_enqueue(&a,g->actual_capacity,incoming,profiles,(uint32_t)fused,b.upstream,&pending,e):
                lie_cuda_attn_layer_deferred_enqueue(&a,incoming,profiles,(uint32_t)fused,b.upstream,&pending,e);
            if(r==LIE_OK && fused)g->write_norm_submissions+=2;
        }
        if(r==LIE_OK)g->hc_status.upmix_submissions+=profiles[0].upmix+profiles[1].upmix;
        if(r!=LIE_OK)goto failed;
        g->pending=pending;g->pending_active=1;++g->layer;g->flagbank^=1;
    } else {
        const lie_cuda_qwen_global_weights *w=lie_cuda_qwen_weights_global(g->weights);if(!w)return borrow_failed(g,e);
        uint64_t residual_bytes=(uint64_t)g->rows*g->c->hidden*g->c->hc_streams*2;
        /* Pinned forward.py::finish first copies b.h to b.streams, then writes
         * the final pending MoE branch into the copied streams. Keep this
         * full-row copy before selecting the last prompt readout row. */
        r=lie_qwen_graph_copy_enqueue(g->h[0],g->h[1],residual_bytes,b.upstream,b.stream,e);if(r!=LIE_OK)goto failed;
        r=flush_pending(g,g->h[1],e);if(r!=LIE_OK)goto failed;b.input=g->h[1];
        if(g->head_mode==LIE_QWEN_HEAD_LAST || g->head_mode==LIE_QWEN_HEAD_NONE) {
            uint64_t row=(uint64_t)g->c->hidden*g->c->hc_streams*2,pss=(uint64_t)(g->c->hidden/256)*g->c->hc_streams*4;
            b.input=(lie_cuda_span){(char*)b.input.data+(g->rows-1)*row,row};
            lie_cuda_span selected={(char*)b.pss.data+(g->rows-1)*pss,pss};
            r=lie_qwen_graph_copy_enqueue(selected,b.pss,pss,b.upstream,b.stream,e);if(r!=LIE_OK)goto failed;
            b.pss.bytes=pss;b.rows=1;
        }
        lie_cuda_head_args a;r=lie_qwen_graph_head(&b,w,&a,e);if(r!=LIE_OK)goto failed;
        lie_cuda_hc_prompt_profile profile=prompt_profile(g,&a.mixer,&w->mixer);
        r=g->head_mode==LIE_QWEN_HEAD_NONE?lie_cuda_head_readout_enqueue(&a,&profile,e):
            profile.upmix?lie_cuda_head_prompt_enqueue(&a,&profile,e):lie_cuda_head_enqueue(&a,e);if(r!=LIE_OK)goto failed;
        g->hc_status.upmix_submissions+=profile.upmix;
        g->flagbank^=1;g->head_done=g->head_mode!=LIE_QWEN_HEAD_NONE;r=seal(g,g->flags[g->flagbank],e);if(r!=LIE_OK)goto failed;
    }
    *next=(lie_cuda_qwen_graph_next){g->sealed?LIE_QWEN_GRAPH_SEALED:LIE_QWEN_GRAPH_MORE,g->layer,g->ple,0};return LIE_OK;
failed:g->failed=1;return r;
}
lie_status lie_cuda_qwen_graph_logits(lie_cuda_qwen_graph *g,lie_cuda_span *out,uint32_t *rows,lie_error *e) {
    lie_status r=check(g,0,e);if(r!=LIE_OK)return r;if(!out || !rows || !g->state || !g->sealed)return fail(e,LIE_INVALID,"Qwen graph has no sealed result");
    lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(g->state,&st,e);if(r!=LIE_OK)return r;
    if(st.phase!=LIE_QWEN_STATE_READY)return fail(e,LIE_INVALID,"Qwen graph result is not complete");
    if(st.cancelled)return fail(e,LIE_CANCELLED,"Qwen graph was cancelled");
    if(st.numerical_status)return fail(e,LIE_BACKEND_FAILED,"Qwen graph numerical validation failed");
    if(!g->head_done)return fail(e,LIE_INVALID,"Qwen graph window requested no logits");
    *rows=g->head_mode==LIE_QWEN_HEAD_LAST?1:g->rows;*out=(lie_cuda_span){g->logits.data,(uint64_t)*rows*g->c->vocab*2};return LIE_OK;
}
lie_status lie_cuda_qwen_graph_retire(lie_cuda_qwen_graph *g,lie_error *e) {
    lie_status r=check(g,1,e);if(r!=LIE_OK)return r;if(!g->state || !g->sealed)return fail(e,LIE_INVALID,"Qwen graph is not sealed");
    lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(g->state,&st,e);if(r!=LIE_OK)return r;
    if(st.phase!=LIE_QWEN_STATE_READY)return fail(e,LIE_INVALID,"Qwen graph has not completed");
    r=lie_cuda_qwen_state_release(g->state,e);if(r!=LIE_OK)return r;g->state=NULL;g->view=(lie_cuda_qwen_state_view){0};g->pending_active=g->multi_active=g->tables_queued=0;g->pending=(lie_cuda_hc_writeback_args){0};return LIE_OK;
}
lie_status lie_cuda_qwen_graph_close(lie_cuda_qwen_graph **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing Qwen graph handle");
    lie_cuda_qwen_graph *g=*handle;if(!g)return LIE_OK;
    lie_status r=check(g,1,e);if(r!=LIE_OK)return r;
    if(g->state) {
        lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(g->state,&st,e);if(r!=LIE_OK)return r;
        if(st.phase!=LIE_QWEN_STATE_FAILED)return fail(e,LIE_INVALID,"Qwen graph has an active transaction");
        r=cuda_result(g,cudaStreamSynchronize(g->view.stream),e);if(r!=LIE_OK)return r;
        r=lie_cuda_qwen_state_release(g->state,e);if(r!=LIE_OK)return r;g->state=NULL;
    }
    g->failed=1;r=retire_preparation(g,e);if(r!=LIE_OK)return r;
    if(g->table_pinned) { r=cuda_result(g,cudaFreeHost(g->table_pinned),e);if(r!=LIE_OK)return r;g->table_pinned=NULL; }
    if(g->arena) { r=g->memory?lie_cuda_memory_retire(g->memory,(lie_cache_buffer){g->arena,g->sizes.device_bytes},e):cuda_result(g,cudaFree(g->arena),e);if(r!=LIE_OK)return r;g->arena=NULL; }
    if(g->pinned) { r=lie_cuda_qwen_weights_unpin(g->weights,e);if(r!=LIE_OK)return r;g->pinned=0; }
    if(g->memory) { r=lie_cuda_memory_unpin(g->memory,e);if(r!=LIE_OK)return r;g->memory=NULL;g->memory_stream=NULL; }
    free(g);*handle=NULL;return LIE_OK;
}
