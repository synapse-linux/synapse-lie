/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen_session.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    const lie_qwen_ple_weights *weights;uint64_t *ids;void *scratch,*staging;
    size_t scratch_bytes,staging_bytes;uint32_t heads,state;
    lie_io_ticket ticket;
    lie_qwen_ple_pipeline_ticket future;
} ple_job;
struct lie_cuda_qwen_session {
    pthread_t owner;int device;lie_cuda_qwen_weights *weights;lie_io *io;const lie_qwen_model_weights *host;
    const lie_qwen_mlx_config *config;lie_cuda_qwen_session_options options;lie_cuda_qwen_session_status status;
    lie_cuda_qwen_state *state;lie_cuda_qwen_graph *graph;lie_cuda_completion *completion;
    lie_cuda_qwen_state_ticket state_ticket;lie_cuda_completion_ticket completion_ticket;
    void *stream,*pinned;uint16_t *logits;uint32_t weight_pin,io_hold,graph_active,stage,waiting,ordinal,poisoned,mode;
    void *sampling_device;lie_cuda_sampling_sizes sampling_sizes;lie_sampling sampling;
    lie_cuda_sampling_result *sample;uint32_t device_sampling;
    ple_job jobs[LIE_QWEN_MLX_PLE_LAYERS];
    lie_qwen_ple_pipeline *pipeline;uint32_t pipeline_pin;
    uint32_t dynamic_cache,prompt_prepared,prompt_tokens;
    lie_cuda_memory *memory;
};
typedef struct {
    lie_cuda_qwen_session_sizes sizes;lie_cuda_qwen_state_sizes state;lie_cuda_qwen_graph_sizes graph;
    uint64_t graph_pinned;
    uint64_t ids[LIE_QWEN_MLX_PLE_LAYERS],scratch[LIE_QWEN_MLX_PLE_LAYERS],staging[LIE_QWEN_MLX_PLE_LAYERS];
    size_t scratch_bytes[LIE_QWEN_MLX_PLE_LAYERS];uint32_t heads[LIE_QWEN_MLX_PLE_LAYERS];
} session_layout;
static lie_status fail(lie_error *e,lie_status r,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r; }
static uint64_t add(uint64_t a,uint64_t b) { return UINT64_MAX-a<b?UINT64_MAX:a+b; }
static uint64_t reserve(uint64_t *total,uint64_t bytes) {
    if(*total>SIZE_MAX-15 || bytes>SIZE_MAX-((*total+15)&~UINT64_C(15))) { *total=UINT64_MAX;return 0; }
    uint64_t at=(*total+15)&~UINT64_C(15);*total=at+bytes;return at;
}
static lie_status layout(const lie_qwen_model_weights *host,const lie_cuda_qwen_session_options *o,session_layout *p,uint32_t original,uint32_t cache_reserve,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || !o || !p || !o->watchdog_ms || o->watchdog_ms>1000)return fail(e,LIE_INVALID,"Invalid Qwen session plan");
    *p=(session_layout){0};lie_cuda_qwen_state_options so={o->capacity,o->max_rows,o->kv_bits,0,0,0};
    lie_cuda_qwen_graph_options go={o->max_rows,o->capacity,o->kv_bits,1,0};
    lie_status r=original==3?lie_cuda_qwen_cycle_plan_dynamic_reserved(c,&so,cache_reserve,&p->state,e):
        original?lie_cuda_qwen_cycle_plan_reserved(c,&so,cache_reserve,&p->state,e):lie_cuda_qwen_state_plan(c,&so,&p->state,e);if(r!=LIE_OK)return r;
    if(original) {
        lie_cuda_qwen_graph_multi_sizes z;r=original==3?lie_cuda_qwen_graph_multi_storage_plan_reserved(host,&go,cache_reserve,&z,e):
            lie_cuda_qwen_graph_multi_plan_reserved(host,&go,cache_reserve,&z,e);if(r!=LIE_OK)return r;
        p->graph=z.graph;p->graph_pinned=z.pinned_bytes;
    } else { r=lie_cuda_qwen_graph_plan(host,&go,&p->graph,e);if(r!=LIE_OK)return r; }
    lie_cuda_sampling_sizes sampling;r=lie_cuda_sampling_plan(c->vocab,&sampling,e);if(r!=LIE_OK)return r;
    uint64_t sampling_bytes=((sampling.scratch_bytes+7)&~UINT64_C(7))+sampling.output_bytes;
    uint64_t h=sizeof(lie_cuda_qwen_session),pin=(((uint64_t)c->vocab*2+7)&~UINT64_C(7))+sizeof(lie_cuda_sampling_result);
    for(unsigned i=0;i<c->ple_count;++i) {
        const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(host,i);lie_qwen_ngram_info ni;
        if(original<2 && lie_qwen_ple_weights_table_bits(w)==16)return fail(e,LIE_UNSUPPORTED,"Non-affine PLE requires a mapped-pipeline session");
        r=lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&ni,e);if(r!=LIE_OK)return r;
        uint64_t count=(uint64_t)o->max_rows*ni.heads;if(count>UINT32_MAX)return fail(e,LIE_INVALID,"Qwen PLE row count overflows");
        lie_affine4_layout g;r=lie_qwen_ple_weights_gather_layout(w,(uint32_t)count,&g,&p->scratch_bytes[i],e);if(r!=LIE_OK)return r;
        p->heads[i]=ni.heads;p->ids[i]=reserve(&h,count*8);p->scratch[i]=original>=2?0:reserve(&h,p->scratch_bytes[i]);p->staging[i]=reserve(&pin,g.bytes);
    }
    if(h==UINT64_MAX || pin==UINT64_MAX)return fail(e,LIE_INVALID,"Qwen session staging size overflows");
    p->sizes.own_host_bytes=h;p->sizes.own_pinned_bytes=pin;
    uint64_t extra=add(add(p->state.metadata_bytes,lie_cuda_qwen_graph_storage()),lie_cuda_completion_storage());
    uint64_t host_bytes=add(h,extra),pinned_bytes=add(add(pin,p->state.pinned_bytes),p->graph_pinned);
    uint64_t device_bytes=add(add(p->graph.device_bytes,p->state.device_bytes),sampling_bytes);
    if(host_bytes>=SIZE_MAX || pinned_bytes>=SIZE_MAX || device_bytes>=SIZE_MAX)return fail(e,LIE_INVALID,"Qwen session size overflows");
    p->sizes.host_bytes=host_bytes;p->sizes.pinned_bytes=pinned_bytes;p->sizes.device_bytes=device_bytes;return LIE_OK;
}
lie_status lie_cuda_qwen_session_plan(const lie_qwen_model_weights *h,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen session size output");
    session_layout p;lie_status r=layout(h,o,&p,0,0,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_cuda_qwen_session_cycle_plan(const lie_qwen_model_weights *h,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original Qwen session size output");
    session_layout p;lie_status r=layout(h,o,&p,1,0,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_cuda_qwen_session_ahead_plan(const lie_qwen_model_weights *h,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing read-ahead Qwen session size output");
    session_layout p;lie_status r=layout(h,o,&p,2,0,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_cuda_qwen_session_ahead_plan_reserved(const lie_qwen_model_weights *h,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_session_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing reserved Qwen session size output");
    session_layout p;lie_status r=layout(h,o,&p,2,reserve,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_cuda_qwen_session_ahead_dynamic_plan_reserved(const lie_qwen_model_weights *h,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_session_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing dynamic Qwen session size output");
    session_layout p;lie_status r=layout(h,o,&p,3,reserve,e);if(r==LIE_OK)*out=p.sizes;return r;
}
static void latch(lie_cuda_qwen_session *s,lie_status r,const lie_error *e) {
    if(s->status.outcome==LIE_OK || (s->status.outcome==LIE_CANCELLED && r!=LIE_CANCELLED)) {
        s->status.outcome=r;s->status.error=e?*e:(lie_error){0};
    }
}
static lie_status broken(lie_cuda_qwen_session *s,lie_error *e,const char *message) {
    if(message)fail(e,LIE_BACKEND_FAILED,message);
    latch(s,LIE_BACKEND_FAILED,e);s->poisoned=1;s->status.phase=LIE_QWEN_SESSION_FAILED;
    for(unsigned i=0;i<s->config->ple_count;++i)if(s->jobs[i].state==1) {
        if(s->pipeline)(void)lie_qwen_ple_pipeline_cancel(s->pipeline,s->jobs[i].future,NULL);
        else lie_io_cancel(s->io,s->jobs[i].ticket);
    }
    return LIE_BACKEND_FAILED;
}
static lie_status cuda_result(lie_cuda_qwen_session *s,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA session owner operation failed: %s",cudaGetErrorString(ce));
    return broken(s,e,NULL);
}
static lie_status check(lie_cuda_qwen_session *s,int failed,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing Qwen session");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Qwen session belongs to another thread");
    int d;lie_status r=cuda_result(s,cudaGetDevice(&d),e);if(r!=LIE_OK)return r;
    if(d!=s->device)return fail(e,LIE_WRONG_OWNER,"Qwen session belongs to another device");
    if(!failed && s->status.phase==LIE_QWEN_SESSION_FAILED)return fail(e,LIE_BACKEND_FAILED,"Qwen session is poisoned");
    return LIE_OK;
}
static int match(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t) { return t.owner==s && t.generation && t.generation==s->status.generation; }
static lie_status create(lie_cuda_qwen_weights *w,lie_io *q,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session **out,uint32_t original,lie_qwen_ple_pipeline *pipeline,uint32_t cache_reserve,lie_cuda_memory *memory,lie_error *e) {
    if(!o || !out || *out || !q)return fail(e,LIE_INVALID,"Invalid Qwen session destination");
    if(!lie_io_is_owner(q))return fail(e,LIE_WRONG_OWNER,"Qwen session I/O queue belongs to another thread");
    lie_cuda_qwen_weight_state ws;lie_status r=lie_cuda_qwen_weights_snapshot(w,&ws,e);if(r!=LIE_OK)return r;
    if(!ws.ready || ws.failed)return fail(e,LIE_INVALID,"Qwen session requires resident text weights");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(w);session_layout p;r=layout(host,o,&p,original,cache_reserve,e);if(r!=LIE_OK)return r;
    if(p.sizes.device_bytes>o->device_budget_bytes || p.sizes.pinned_bytes>o->pinned_budget_bytes || p.sizes.host_bytes>o->host_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Qwen session exceeds memory budget");
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);lie_io_state io;
    if(lie_io_snapshot(q,&io)!=LIE_IO_OK || io.stopping || io.capacity<c->ple_count || io.argument_bytes<sizeof(lie_qwen_ple_read))return fail(e,LIE_INVALID,"Qwen session requires a compatible live I/O queue");
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine Qwen session device");
    lie_cuda_qwen_session *s=calloc(1,(size_t)p.sizes.own_host_bytes);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen session staging");
    s->owner=pthread_self();s->device=device;s->weights=w;s->host=host;s->config=c;s->io=q;s->options=*o;s->dynamic_cache=original==3;s->status.phase=LIE_QWEN_SESSION_FAILED;*out=s;
    if(memory) { r=lie_cuda_memory_pin(memory,&s->stream,e);if(r!=LIE_OK)return r;s->memory=memory; }
    if(pipeline) { r=lie_qwen_ple_pipeline_pin(pipeline,host,q,o->max_rows,e);if(r!=LIE_OK)return r;s->pipeline=pipeline;s->pipeline_pin=1; }
    r=lie_cuda_qwen_weights_pin(w,e);if(r!=LIE_OK)return broken(s,e,NULL);s->weight_pin=1;
    lie_cuda_qwen_graph_options go={o->max_rows,o->capacity,o->kv_bits,1,p.graph.device_bytes};
    r=memory?lie_cuda_qwen_graph_multi_storage_create_shared_reserved(w,&go,cache_reserve,p.graph_pinned,memory,&s->graph,e):
        original==3?lie_cuda_qwen_graph_multi_storage_create_reserved(w,&go,cache_reserve,p.graph_pinned,&s->graph,e):
        original?lie_cuda_qwen_graph_multi_create_reserved(w,&go,cache_reserve,p.graph_pinned,&s->graph,e):lie_cuda_qwen_graph_create(w,&go,&s->graph,e);if(r!=LIE_OK)return broken(s,e,NULL);
    lie_cuda_qwen_state_options so={o->capacity,o->max_rows,o->kv_bits,0,p.state.device_bytes,p.state.pinned_bytes};
    r=memory?lie_cuda_qwen_cycle_create_dynamic_shared_reserved(c,&so,cache_reserve,memory,&s->state,e):
        original==3?lie_cuda_qwen_cycle_create_dynamic_reserved(c,&so,cache_reserve,&s->state,e):
        original?lie_cuda_qwen_cycle_create_reserved(c,&so,cache_reserve,&s->state,e):lie_cuda_qwen_state_create(c,&so,&s->state,e);if(r!=LIE_OK)return broken(s,e,NULL);
    lie_cuda_qwen_state_view v;r=lie_cuda_qwen_state_borrow(s->state,&v,e);if(r!=LIE_OK)return broken(s,e,NULL);s->stream=v.stream;
    lie_wake_options wo={o->watchdog_ms,lie_cuda_completion_storage()};r=lie_cuda_completion_create(s->stream,&wo,&s->completion,e);if(r!=LIE_OK)return broken(s,e,NULL);
    r=cuda_result(s,cudaMallocHost(&s->pinned,(size_t)p.sizes.own_pinned_bytes),e);if(r!=LIE_OK)return r;s->logits=s->pinned;
    s->sample=(lie_cuda_sampling_result*)((char*)s->pinned+(((uint64_t)c->vocab*2+7)&~UINT64_C(7)));
    r=lie_cuda_sampling_plan(c->vocab,&s->sampling_sizes,e);if(r!=LIE_OK)return broken(s,e,NULL);
    uint64_t sampling_bytes=((s->sampling_sizes.scratch_bytes+7)&~UINT64_C(7))+s->sampling_sizes.output_bytes;
    r=memory?lie_cuda_memory_allocate(memory,sampling_bytes,&s->sampling_device,e):cuda_result(s,cudaMalloc(&s->sampling_device,(size_t)sampling_bytes),e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<c->ple_count;++i)s->jobs[i]=(ple_job){.weights=lie_qwen_model_weights_ple(host,i),.heads=p.heads[i],
        .ids=(uint64_t*)((char*)s+p.ids[i]),.scratch=original>=2?NULL:(char*)s+p.scratch[i],.scratch_bytes=original>=2?0:p.scratch_bytes[i],.staging=(char*)s->pinned+p.staging[i]};
    s->status.phase=LIE_QWEN_SESSION_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_session_create(lie_cuda_qwen_weights *w,lie_io *q,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session **out,lie_error *e) {return create(w,q,o,out,0,NULL,0,NULL,e);}
lie_status lie_cuda_qwen_session_cycle_create(lie_cuda_qwen_weights *w,lie_io *q,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session **out,lie_error *e) {return create(w,q,o,out,1,NULL,0,NULL,e);}
lie_status lie_cuda_qwen_session_ahead_create(lie_cuda_qwen_weights *w,lie_io *q,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_session **out,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing shared PLE pipeline");
    return create(w,q,o,out,2,p,0,NULL,e);
}
lie_status lie_cuda_qwen_session_ahead_create_reserved(lie_cuda_qwen_weights *w,lie_io *q,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_session **out,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing shared PLE pipeline");
    return create(w,q,o,out,2,p,reserve,NULL,e);
}
lie_status lie_cuda_qwen_session_ahead_dynamic_create_reserved(lie_cuda_qwen_weights *w,lie_io *q,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_session **out,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing shared PLE pipeline");
    return create(w,q,o,out,3,p,reserve,NULL,e);
}
lie_status lie_cuda_qwen_session_ahead_dynamic_create_shared_reserved(lie_cuda_qwen_weights *w,lie_io *q,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_memory *memory,lie_cuda_qwen_session **out,lie_error *e) {
    if(!p || !memory)return fail(e,LIE_INVALID,"Missing shared Qwen resources");
    return create(w,q,o,out,3,p,reserve,memory,e);
}
/* Frozen v0.6.1 Core keeps depth6 even for AR. Whole-prompt admission and
 * pre-round room checks both request depth+2 extra positions, clipped to the
 * physical limit. Resource preparation never publishes accepted history. */
static lie_status prepare_cache(lie_cuda_qwen_session *s,uint32_t position,lie_error *e) {
    lie_cuda_qwen_cache_status z;lie_status r=lie_cuda_qwen_state_cache_snapshot(s->state,&z,e);if(r!=LIE_OK)return broken(s,e,NULL);
    uint32_t needed=position+8u;if(needed>z.limit)needed=z.limit;
    r=lie_cuda_qwen_state_cache_ensure(s->state,needed,e);return r==LIE_OK?r:broken(s,e,NULL);
}
lie_status lie_cuda_qwen_session_prepare_prompt(lie_cuda_qwen_session *s,uint32_t prompt,uint32_t outputs,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!s->dynamic_cache || s->prompt_prepared || s->status.phase!=LIE_QWEN_SESSION_IDLE || s->status.position ||
       !prompt || prompt>s->options.capacity || !outputs || outputs>s->options.capacity-prompt)
        return fail(e,LIE_INVALID,"Invalid complete Qwen prompt admission");
    r=prepare_cache(s,prompt,e);if(r!=LIE_OK)return r;
    s->prompt_tokens=prompt;s->prompt_prepared=1;return LIE_OK;
}
lie_status lie_cuda_qwen_session_cache_snapshot(lie_cuda_qwen_session *s,lie_cuda_qwen_cache_status *out,lie_error *e) {
    lie_status r=check(s,1,e);if(r!=LIE_OK)return r;
    return lie_cuda_qwen_state_cache_snapshot(s->state,out,e);
}
lie_status lie_cuda_qwen_session_recycle(lie_cuda_qwen_session *s,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!s->dynamic_cache || s->status.phase!=LIE_QWEN_SESSION_IDLE || s->status.rows || s->graph_active || s->io_hold)
        return fail(e,LIE_INVALID,"Qwen slot recycle requires a retired dynamic idle session");
    for(uint32_t i=0;i<s->config->ple_count;++i)if(s->jobs[i].state)
        return fail(e,LIE_INVALID,"Qwen slot still has a PLE consumer");
    r=lie_cuda_qwen_state_recycle(s->state,e);
    if(r!=LIE_OK) {
        if(r!=LIE_INVALID && r!=LIE_WRONG_OWNER)return broken(s,e,NULL);
        return r;
    }
    uint64_t generation=s->status.generation;
    s->status=(lie_cuda_qwen_session_status){.generation=generation,.phase=LIE_QWEN_SESSION_IDLE};
    s->stage=s->waiting=s->ordinal=s->mode=s->prompt_prepared=s->prompt_tokens=s->device_sampling=0;
    return LIE_OK;
}
static void cancel_reads(lie_cuda_qwen_session *s) {
    for(unsigned i=0;i<s->config->ple_count;++i)if(s->jobs[i].state==1) {
        if(s->pipeline)(void)lie_qwen_ple_pipeline_cancel(s->pipeline,s->jobs[i].future,NULL);
        else lie_io_cancel(s->io,s->jobs[i].ticket);
    }
}
static lie_status collect(lie_cuda_qwen_session *s,lie_error *e) {
    for(unsigned i=0;i<s->config->ple_count;++i) {
        ple_job *j=&s->jobs[i];if(j->state!=1)continue;
        if(s->pipeline) {
            lie_qwen_ple_pipeline_result out;lie_status r=lie_qwen_ple_pipeline_observe(s->pipeline,j->future,&out,e);if(r!=LIE_OK)return broken(s,e,NULL);
            if(!out.ready)continue;
            j->state=2;
            if(out.status!=LIE_OK && out.status!=LIE_CANCELLED) { latch(s,LIE_BACKEND_FAILED,&out.error);s->poisoned=1;cancel_reads(s); }
            else if(out.cancelled || out.status==LIE_CANCELLED) {
                lie_error ce={0};fail(&ce,LIE_CANCELLED,"Qwen session PLE read was cancelled");latch(s,LIE_CANCELLED,&ce);s->status.cancelled=1;cancel_reads(s);
            } else {
                if(!out.data || out.bytes!=j->staging_bytes)return broken(s,e,"Invalid Qwen read-ahead result shape");
                memcpy(j->staging,out.data,out.bytes);
                s->status.read_source_bytes=add(s->status.read_source_bytes,out.stats.source_bytes);s->status.read_staged_bytes=add(s->status.read_staged_bytes,out.stats.staged_bytes);
            }
            continue;
        }
        lie_io_result out;lie_io_status r=lie_io_take_ticket(s->io,j->ticket,&out);
        if(r==LIE_IO_WOULD_BLOCK)continue;
        if(r!=LIE_IO_OK)return broken(s,e,"Cannot claim Qwen session PLE result");
        j->state=2;
        if(out.status!=LIE_OK && out.status!=LIE_CANCELLED) { latch(s,LIE_BACKEND_FAILED,&out.error);s->poisoned=1;cancel_reads(s); }
        else if(out.cancelled || out.status==LIE_CANCELLED) {
            lie_error ce={0};fail(&ce,LIE_CANCELLED,"Qwen session PLE read was cancelled");latch(s,LIE_CANCELLED,&ce);s->status.cancelled=1;cancel_reads(s);
        } else {
            if(out.argument_bytes!=sizeof(lie_qwen_ple_read))return broken(s,e,"Invalid Qwen session PLE descriptor");
            const lie_qwen_ple_read *read=out.arguments;
            s->status.read_source_bytes=add(s->status.read_source_bytes,read->stats.source_bytes);s->status.read_staged_bytes=add(s->status.read_staged_bytes,read->stats.staged_bytes);
        }
    }
    return LIE_OK;
}
static unsigned pending(lie_cuda_qwen_session *s) { unsigned n=0;for(unsigned i=0;i<s->config->ple_count;++i)n+=s->jobs[i].state==1;return n; }
static lie_status release_reads(lie_cuda_qwen_session *s,lie_error *e) {
    for(unsigned i=0;i<s->config->ple_count;++i)if(s->jobs[i].state==2) {
        if(s->pipeline) { lie_status r=lie_qwen_ple_pipeline_release(s->pipeline,s->jobs[i].future,e);if(r!=LIE_OK)return broken(s,e,NULL); }
        else if(lie_io_release(s->io,s->jobs[i].ticket)!=LIE_IO_OK)return broken(s,e,"Cannot release Qwen session PLE result");
        s->jobs[i].state=0;
    }
    if(s->io_hold) { lie_status r=lie_cuda_qwen_state_release(s->state,e);if(r!=LIE_OK)return broken(s,e,NULL);s->io_hold=0; }return LIE_OK;
}
lie_status lie_cuda_qwen_session_admit(lie_cuda_qwen_session *s,uint32_t next,uint32_t *accepted,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!accepted || next>1 || s->status.phase!=LIE_QWEN_SESSION_IDLE)return fail(e,LIE_INVALID,"Invalid Qwen window admission");
    if(s->pipeline)return lie_qwen_ple_pipeline_admit(s->pipeline,next,accepted,e);
    lie_io_state io;if(lie_io_snapshot(s->io,&io)!=LIE_IO_OK || io.stopping)return fail(e,LIE_BACKEND_FAILED,"Qwen session I/O queue is stopping");
    if(io.submitted>UINT64_MAX-s->config->ple_count)return fail(e,LIE_RESOURCE_LIMIT,"Qwen session I/O ticket space is exhausted");
    *accepted=io.capacity-io.queued-io.running-io.ready-io.borrowed>=s->config->ple_count;return LIE_OK;
}
lie_status lie_cuda_qwen_session_begin_next(lie_cuda_qwen_session *s,const int32_t *ids,uint32_t rows,uint32_t mode,const int32_t *next,uint32_t next_rows,lie_cuda_qwen_session_ticket *out,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!out || !ids || !rows || rows>s->options.max_rows || s->status.position>s->options.capacity || rows>s->options.capacity-s->status.position || mode>LIE_QWEN_SESSION_PREFILL_STATE || s->status.phase!=LIE_QWEN_SESSION_IDLE || s->status.generation==UINT64_MAX)return fail(e,LIE_INVALID,"Qwen session cannot begin this window");
    if(s->dynamic_cache && (!s->prompt_prepared || (mode==LIE_QWEN_SESSION_DECODE?(rows!=1 || s->status.position<s->prompt_tokens):
       (s->status.position>s->prompt_tokens || rows>s->prompt_tokens-s->status.position))))
        return fail(e,LIE_INVALID,"Qwen window differs from its admitted complete prompt");
    for(unsigned i=0;i<rows;++i)if(ids[i]<0 || (uint32_t)ids[i]>=s->config->vocab)return fail(e,LIE_INVALID,"Invalid Qwen session token ID");
    if(next_rows && (!s->pipeline || !next || mode==LIE_QWEN_SESSION_DECODE || next_rows>s->options.max_rows || next_rows>s->options.capacity-s->status.position-rows ||
       (s->dynamic_cache && next_rows>s->prompt_tokens-s->status.position-rows)))return fail(e,LIE_INVALID,"Invalid Qwen next prompt piece");
    for(unsigned i=0;i<next_rows;++i)if(next[i]<0 || (uint32_t)next[i]>=s->config->vocab)return fail(e,LIE_INVALID,"Invalid Qwen next-piece token ID");
    uint32_t admitted;r=lie_cuda_qwen_session_admit(s,next_rows!=0,&admitted,e);if(r!=LIE_OK)return r;
    if(!admitted)return fail(e,LIE_RESOURCE_LIMIT,"Qwen session I/O pipeline has no capacity");
    /* Original round checks room before _fill; the final prompt pass joins
     * its first decode in that same round without a second _make_room. */
    if(s->dynamic_cache && mode==LIE_QWEN_SESSION_DECODE && s->status.position>s->prompt_tokens) {
        r=prepare_cache(s,s->status.position,e);if(r!=LIE_OK)return r;
    }
    if(next_rows && lie_qwen_ple_pipeline_storage(s->pipeline)==LIE_QWEN_PLE_SSD) {
        lie_cuda_qwen_state_view v;r=lie_cuda_qwen_state_borrow(s->state,&v,e);if(r!=LIE_OK)return broken(s,e,NULL);
        for(unsigned i=0;i<s->config->ple_count;++i) {
            if(lie_qwen_ple_pipeline_table_storage(s->pipeline,i)!=LIE_QWEN_PLE_SSD)continue;
            ple_job *j=&s->jobs[i];int32_t history[LIE_QWEN_NGRAM_MAX-1];const lie_qwen_ngram *ngram=lie_qwen_ple_weights_ngram(j->weights);
            r=lie_qwen_ngram_history(ngram,v.history,ids,rows,history,e);if(r!=LIE_OK)return broken(s,e,NULL);
            r=lie_qwen_ngram_ids(ngram,history,next,next_rows,j->ids,(size_t)next_rows*j->heads,e);if(r!=LIE_OK)return broken(s,e,NULL);
            r=lie_qwen_ple_pipeline_prefetch(s->pipeline,i,j->ids,next_rows*j->heads,&admitted,e);if(r!=LIE_OK || !admitted)return broken(s,e,"Admitted Qwen next-piece read could not start");
        }
    }
    s->status.outcome=LIE_OK;s->status.error=(lie_error){0};s->status.cancelled=0;s->status.rows=rows;s->mode=mode;s->stage=s->waiting=0;
    r=lie_cuda_qwen_state_begin(s->state,ids,rows,&s->state_ticket,e);if(r!=LIE_OK)return broken(s,e,NULL);
    s->status.generation=s->state_ticket.generation;*out=(lie_cuda_qwen_session_ticket){s,s->status.generation};
    r=lie_cuda_qwen_graph_begin(s->graph,s->state,s->state_ticket,mode!=LIE_QWEN_SESSION_DECODE,mode==LIE_QWEN_SESSION_PREFILL_STATE?LIE_QWEN_HEAD_NONE:LIE_QWEN_HEAD_LAST,e);if(r!=LIE_OK)return broken(s,e,NULL);s->graph_active=1;
    r=lie_cuda_qwen_state_hold(s->state,e);if(r!=LIE_OK)return broken(s,e,NULL);s->io_hold=1;
    lie_cuda_qwen_state_view v;r=lie_cuda_qwen_state_borrow(s->state,&v,e);if(r!=LIE_OK)return broken(s,e,NULL);
    for(unsigned i=0;i<s->config->ple_count;++i) {
        ple_job *j=&s->jobs[i];uint32_t count=rows*j->heads;
        r=lie_qwen_ngram_ids(lie_qwen_ple_weights_ngram(j->weights),v.history,v.tokens,rows,j->ids,count,e);if(r!=LIE_OK)return broken(s,e,NULL);
        lie_affine4_layout l;size_t scratch;r=lie_qwen_ple_weights_gather_layout(j->weights,count,&l,&scratch,e);if(r!=LIE_OK)return broken(s,e,NULL);j->staging_bytes=l.bytes;
        if(s->pipeline) {
            r=lie_qwen_ple_pipeline_gather(s->pipeline,i,j->ids,count,&j->future,&admitted,e);if(r!=LIE_OK || !admitted)return broken(s,e,"Cannot submit admitted Qwen PLE lookup");
        } else {
            lie_qwen_ple_read request={.weights=j->weights,.ids=j->ids,.count=count,.output=j->staging,.scratch=j->scratch,.output_bytes=l.bytes,.scratch_bytes=j->scratch_bytes};
            if(lie_io_submit(s->io,lie_qwen_ple_read_run,&request,sizeof(request),&j->ticket)!=LIE_IO_OK)return broken(s,e,"Cannot submit Qwen session PLE read");
        }
        j->state=1;
    }
    s->status.phase=LIE_QWEN_SESSION_RUNNABLE;return LIE_OK;
}
lie_status lie_cuda_qwen_session_begin(lie_cuda_qwen_session *s,const int32_t *ids,uint32_t rows,uint32_t mode,lie_cuda_qwen_session_ticket *out,lie_error *e) {
    return lie_cuda_qwen_session_begin_next(s,ids,rows,mode,NULL,0,out,e);
}
static lie_status arm(lie_cuda_qwen_session *s,unsigned stage,lie_error *e) {
    lie_status r=lie_cuda_completion_arm(s->completion,&s->completion_ticket,e);if(r!=LIE_OK)return broken(s,e,NULL);
    s->stage=stage;s->status.phase=LIE_QWEN_SESSION_WAIT_GPU;return LIE_OK;
}
lie_status lie_cuda_qwen_session_advance(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!match(s,t) || s->status.phase==LIE_QWEN_SESSION_IDLE)return fail(e,LIE_INVALID,"Inactive Qwen session ticket");
    if(s->status.phase==LIE_QWEN_SESSION_READY)return LIE_OK;
    if(s->stage==4) {
        uint32_t done=0;r=lie_cuda_completion_observe(s->completion,s->completion_ticket,&done,e);if(r!=LIE_OK)return broken(s,e,NULL);if(!done)return LIE_OK;
        r=lie_cuda_completion_retire(s->completion,s->completion_ticket,e);if(r!=LIE_OK)return broken(s,e,NULL);
        r=lie_cuda_qwen_state_poll(s->state,s->state_ticket,&done,e);if(r!=LIE_OK || !done)return broken(s,e,"Original Qwen acceptance completion is inconsistent");
        lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(s->state,&st,e);if(r!=LIE_OK)return broken(s,e,NULL);
        if(st.phase!=LIE_QWEN_STATE_IDLE)return broken(s,e,"Original Qwen acceptance did not retire");
        s->status.position=st.position;s->status.rows=0;s->status.phase=LIE_QWEN_SESSION_IDLE;return LIE_OK;
    }
    r=collect(s,e);if(r!=LIE_OK)return r;
    if(!s->stage) {
        if(s->status.outcome!=LIE_OK) { r=lie_cuda_qwen_graph_abort(s->graph,e);if(r!=LIE_OK)return broken(s,e,NULL);return arm(s,1,e); }
        if(s->waiting && s->jobs[s->ordinal].state!=2) { s->status.phase=LIE_QWEN_SESSION_WAIT_IO;return LIE_OK; }
        lie_cuda_qwen_graph_next n;ple_job *j=s->waiting?&s->jobs[s->ordinal]:NULL;
        r=lie_cuda_qwen_graph_step(s->graph,j?j->staging:NULL,j?j->staging_bytes:0,&n,e);if(r!=LIE_OK)return broken(s,e,NULL);s->waiting=0;
        if(n.progress==LIE_QWEN_GRAPH_SEALED)return arm(s,1,e);
        s->status.phase=LIE_QWEN_SESSION_RUNNABLE;
        if(n.progress==LIE_QWEN_GRAPH_PLE) {
            if(n.ple_ordinal>=s->config->ple_count || n.ple_bytes!=s->jobs[n.ple_ordinal].staging_bytes)return broken(s,e,"Qwen session PLE demand differs from plan");
            s->waiting=1;s->ordinal=n.ple_ordinal;if(s->jobs[s->ordinal].state!=2)s->status.phase=LIE_QWEN_SESSION_WAIT_IO;
        }
        return LIE_OK;
    }
    if(s->stage<3) {
        uint32_t done=0;r=lie_cuda_completion_observe(s->completion,s->completion_ticket,&done,e);if(r!=LIE_OK)return broken(s,e,NULL);if(!done)return LIE_OK;
        r=lie_cuda_completion_retire(s->completion,s->completion_ticket,e);if(r!=LIE_OK)return broken(s,e,NULL);
        if(s->stage==1) {
            r=lie_cuda_qwen_state_poll(s->state,s->state_ticket,&done,e);if(r!=LIE_OK || !done)return broken(s,e,"Qwen session state completion is inconsistent");
            lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(s->state,&st,e);if(r!=LIE_OK)return broken(s,e,NULL);
            if(st.numerical_status && !st.cancelled) { lie_error ne={0};fail(&ne,LIE_BACKEND_FAILED,"Qwen session numerical validation failed");latch(s,LIE_BACKEND_FAILED,&ne); }
            if(s->status.outcome==LIE_OK && s->mode!=LIE_QWEN_SESSION_PREFILL_STATE) {
                lie_cuda_span logits;uint32_t nr;r=lie_cuda_qwen_graph_logits(s->graph,&logits,&nr,e);if(r!=LIE_OK)return broken(s,e,NULL);
                if(nr!=1 || logits.bytes!=(uint64_t)s->config->vocab*2)return broken(s,e,"Invalid Qwen session head shape");
                void *destination=s->logits,*source=logits.data;size_t bytes=(size_t)logits.bytes;
                if(s->device_sampling) {
                    void *output=(char*)s->sampling_device+((s->sampling_sizes.scratch_bytes+7)&~UINT64_C(7));
                    lie_cuda_sampling_args a={.abi_version=LIE_CUDA_SAMPLING_ABI,.struct_bytes=sizeof(a),.vocab=s->config->vocab,
                        .position=(uint64_t)s->status.position+s->status.rows,.sampling=s->sampling,.stream=s->stream,.logits=logits,
                        .scratch={s->sampling_device,s->sampling_sizes.scratch_bytes},.output={output,s->sampling_sizes.output_bytes}};
                    r=lie_cuda_sampling_enqueue(&a,e);if(r!=LIE_OK)return broken(s,e,NULL);
                    destination=s->sample;source=output;bytes=sizeof(*s->sample);
                }
                r=cuda_result(s,cudaMemcpyAsync(destination,source,bytes,cudaMemcpyDeviceToHost,s->stream),e);if(r!=LIE_OK)return r;return arm(s,2,e);
            }
        }
        if(s->stage==2 && s->device_sampling && !s->status.cancelled && s->status.outcome==LIE_OK &&
           (s->sample->status || s->sample->token<0 || (uint32_t)s->sample->token>=s->config->vocab)) {
            lie_error se={0};fail(&se,LIE_BACKEND_FAILED,"Qwen device sampling validation failed");latch(s,LIE_BACKEND_FAILED,&se);
        }
        s->stage=3;
    }
    if(pending(s)) { s->status.phase=LIE_QWEN_SESSION_WAIT_IO;return LIE_OK; }
    r=release_reads(s,e);if(r!=LIE_OK)return r;s->status.phase=LIE_QWEN_SESSION_READY;return LIE_OK;
}
int lie_cuda_qwen_session_fd(const lie_cuda_qwen_session *s,unsigned kind) { return s?lie_cuda_completion_fd(s->completion,kind):-1; }
lie_status lie_cuda_qwen_session_snapshot(lie_cuda_qwen_session *s,lie_cuda_qwen_session_status *out,lie_error *e) {
    lie_status r=check(s,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing Qwen session snapshot");*out=s->status;out->pending_io=pending(s);out->borrowed_io=0;
    for(unsigned i=0;i<s->config->ple_count;++i)out->borrowed_io+=s->jobs[i].state==2;
    return LIE_OK;
}
lie_status lie_cuda_qwen_session_cancel(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;if(!match(s,t) || s->status.phase==LIE_QWEN_SESSION_IDLE)return fail(e,LIE_INVALID,"Inactive Qwen session ticket");
    lie_error ce={0};fail(&ce,LIE_CANCELLED,"Qwen session window was cancelled");latch(s,LIE_CANCELLED,&ce);s->status.cancelled=1;cancel_reads(s);
    r=lie_cuda_qwen_state_cancel(s->state,s->state_ticket,e);if(r!=LIE_OK)return broken(s,e,NULL);
    if(!s->stage)s->status.phase=LIE_QWEN_SESSION_RUNNABLE;
    return LIE_OK;
}
lie_status lie_cuda_qwen_session_logits(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,const uint16_t **out,uint32_t *vocab,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!out || !vocab || !match(s,t) || s->status.phase!=LIE_QWEN_SESSION_READY)return fail(e,LIE_INVALID,"Qwen session logits are not complete");
    if(s->status.outcome!=LIE_OK) { if(e)*e=s->status.error;return s->status.outcome; }
    if(s->mode==LIE_QWEN_SESSION_PREFILL_STATE || s->device_sampling)return fail(e,LIE_INVALID,"Qwen session window has no host logits loan");
    *out=s->logits;*vocab=s->config->vocab;return LIE_OK;
}
lie_status lie_cuda_qwen_session_sampling(lie_cuda_qwen_session *s,const lie_sampling *o,uint32_t *selected,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!selected || s->status.phase!=LIE_QWEN_SESSION_IDLE || s->status.position)return fail(e,LIE_INVALID,"Qwen sampling requires an idle empty session");
    uint32_t supported;r=lie_cuda_sampling_supported(s->config->vocab,o,&supported,e);if(r!=LIE_OK)return r;
    s->sampling=*o;s->device_sampling=supported;*selected=supported;return LIE_OK;
}
lie_status lie_cuda_qwen_session_token(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,const int32_t **out,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!out || !match(s,t) || s->status.phase!=LIE_QWEN_SESSION_READY)return fail(e,LIE_INVALID,"Qwen session token is not complete");
    if(s->status.outcome!=LIE_OK) { if(e)*e=s->status.error;return s->status.outcome; }
    if(!s->device_sampling || s->mode==LIE_QWEN_SESSION_PREFILL_STATE)return fail(e,LIE_INVALID,"Qwen session window requested no device token");
    *out=&s->sample->token;return LIE_OK;
}
lie_status lie_cuda_qwen_session_resolve(lie_cuda_qwen_session *s,lie_cuda_qwen_session_ticket t,uint32_t accept,lie_error *e) {
    lie_status r=check(s,0,e);if(r!=LIE_OK)return r;
    if(!match(s,t) || s->status.phase!=LIE_QWEN_SESSION_READY || accept>1)return fail(e,LIE_INVALID,"Qwen session is not ready to resolve");
    if(accept && s->status.outcome!=LIE_OK) { if(e)*e=s->status.error;return s->status.outcome; }
    r=lie_cuda_qwen_graph_retire(s->graph,e);if(r!=LIE_OK)return broken(s,e,NULL);s->graph_active=0;
    r=lie_cuda_qwen_state_resolve(s->state,s->state_ticket,accept,e);if(r!=LIE_OK)return broken(s,e,NULL);
    lie_cuda_qwen_state_status st;r=lie_cuda_qwen_state_snapshot(s->state,&st,e);if(r!=LIE_OK)return broken(s,e,NULL);
    if(st.phase==LIE_QWEN_STATE_COMMITTING)return arm(s,4,e);
    if(accept)s->status.position+=s->status.rows;
    s->status.rows=0;s->status.phase=s->poisoned?LIE_QWEN_SESSION_FAILED:LIE_QWEN_SESSION_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_session_close(lie_cuda_qwen_session **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing Qwen session handle");
    lie_cuda_qwen_session *s=*handle;if(!s)return LIE_OK;
    lie_status r=check(s,1,e);if(r!=LIE_OK)return r;
    if(!(s->status.phase==LIE_QWEN_SESSION_IDLE || s->status.phase==LIE_QWEN_SESSION_FAILED))return fail(e,LIE_INVALID,"Qwen session still has an active window");
    s->status.phase=LIE_QWEN_SESSION_FAILED;cancel_reads(s);r=collect(s,e);if(r!=LIE_OK)return r;
    if(pending(s))return fail(e,LIE_INVALID,"Qwen session is waiting for PLE retirement");
    lie_cuda_qwen_state_status st={0};
    if(s->state) {
        r=lie_cuda_qwen_state_snapshot(s->state,&st,e);if(r!=LIE_OK)return r;
        if(st.phase==LIE_QWEN_STATE_ACTIVE) {
            if(s->graph_active)r=lie_cuda_qwen_graph_abort(s->graph,e);
            else { r=lie_cuda_qwen_state_cancel(s->state,s->state_ticket,e);if(r==LIE_OK)r=lie_cuda_qwen_state_seal(s->state,s->state_ticket,(lie_cuda_span){0},e); }
            if(r!=LIE_OK)return r;
            st.phase=LIE_QWEN_STATE_SEALED;
        }
    }
    if(s->stream) { r=cuda_result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r; }
    if(s->state && st.phase==LIE_QWEN_STATE_COMMITTING) {
        uint32_t done;r=lie_cuda_qwen_state_poll(s->state,s->state_ticket,&done,e);if(r!=LIE_OK)return r;
        if(!done)return fail(e,LIE_BACKEND_FAILED,"Original Qwen acceptance remains pending after drain");
        r=lie_cuda_qwen_state_snapshot(s->state,&st,e);if(r!=LIE_OK)return r;
    }
    r=release_reads(s,e);if(r!=LIE_OK)return r;
    if(s->completion) {
        lie_cuda_completion_state cs;r=lie_cuda_completion_snapshot(s->completion,&cs,e);if(r!=LIE_OK)return r;
        if(cs.phase==LIE_CUDA_COMPLETION_ARMED) { uint32_t done;r=lie_cuda_completion_observe(s->completion,s->completion_ticket,&done,e);if(r!=LIE_OK)return r;if(!done)return fail(e,LIE_BACKEND_FAILED,"Qwen completion remains pending after drain");cs.phase=LIE_CUDA_COMPLETION_READY; }
        if(cs.phase==LIE_CUDA_COMPLETION_READY) { r=lie_cuda_completion_retire(s->completion,s->completion_ticket,e);if(r!=LIE_OK)return r; }
        r=lie_cuda_completion_close(&s->completion,e);if(r!=LIE_OK)return r;
    }
    if(s->state && st.phase==LIE_QWEN_STATE_SEALED) { uint32_t done;r=lie_cuda_qwen_state_poll(s->state,s->state_ticket,&done,e);if(r!=LIE_OK)return r;if(!done)return fail(e,LIE_BACKEND_FAILED,"Qwen state remains pending after drain");st.phase=LIE_QWEN_STATE_READY; }
    if(s->graph_active && st.phase==LIE_QWEN_STATE_READY) { r=lie_cuda_qwen_graph_retire(s->graph,e);if(r!=LIE_OK)return r;s->graph_active=0; }
    if(s->state && st.phase==LIE_QWEN_STATE_READY) { r=lie_cuda_qwen_state_resolve(s->state,s->state_ticket,0,e);if(r!=LIE_OK)return r; }
    if(s->sampling_device) {
        uint64_t bytes=((s->sampling_sizes.scratch_bytes+7)&~UINT64_C(7))+s->sampling_sizes.output_bytes;
        r=s->memory?lie_cuda_memory_retire(s->memory,(lie_cache_buffer){s->sampling_device,bytes},e):cuda_result(s,cudaFree(s->sampling_device),e);
        if(r!=LIE_OK)return r;
        s->sampling_device=NULL;
    }
    r=lie_cuda_qwen_graph_close(&s->graph,e);if(r!=LIE_OK)return r;s->graph_active=0;
    r=lie_cuda_qwen_state_close(&s->state,e);if(r!=LIE_OK)return r;s->stream=NULL;
    if(s->pinned) { r=cuda_result(s,cudaFreeHost(s->pinned),e);if(r!=LIE_OK)return r;s->pinned=NULL; }
    if(s->weight_pin) { r=lie_cuda_qwen_weights_unpin(s->weights,e);if(r!=LIE_OK)return r;s->weight_pin=0; }
    if(s->pipeline_pin) { r=lie_qwen_ple_pipeline_unpin(s->pipeline,e);if(r!=LIE_OK)return r;s->pipeline_pin=0; }
    if(s->memory) { r=lie_cuda_memory_unpin(s->memory,e);if(r!=LIE_OK)return r;s->memory=NULL; }
    free(s);*handle=NULL;return LIE_OK;
}
