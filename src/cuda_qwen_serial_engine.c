/* SPDX-License-Identifier: MIT */
/* Original Engine, optional Graphs.warm, decode.warm, cache, generate facade. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,uint64_t n,size_t a) {uintptr_t x=(uintptr_t)p;return x && !(x%a) && n<=SIZE_MAX && n<=UINTPTR_MAX-x;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_status checked(lie_cuda_qwen_serial_engine *g,uint32_t failed,lie_error *e) {
    if(!g || !g->model)return fail(e,LIE_INVALID,"Missing original serial engine facade");
    TRY(lie_qser_owner(g->model,1,e));
    if(g->model->engine!=g || g->enter)return fail(e,LIE_INVALID,"Original serial engine is detached or reentered");
    if(!failed && (g->phase==LIE_QENGINE_FAILED || g->closing || g->model->phase==LIE_QSER_FAILED))
        return fail(e,LIE_BACKEND_FAILED,"Original serial engine is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_engine *g,lie_status r) {g->phase=LIE_QENGINE_FAILED;return lie_qser_poison(g->model,r);}
static lie_status create_engine(lie_cuda_qwen_weights *w,lie_cuda_memory *memory,lie_io *io,
    lie_qwen_ple_pipeline *pipeline,lie_cuda_completion *completion,const lie_cuda_qwen_serial_engine_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,uint32_t tables,uint64_t budget,uint64_t estimate,lie_cuda_qwen_serial_engine **out,lie_error *e) {
    if(!w || !memory || !io || !pipeline || !completion || !span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_engine_options)) ||
       o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || o->graphs>1 ||
       !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_engine *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid original serial engine facade construction");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(w);
    lie_cuda_qwen_serial_cache_markers empty={1,sizeof(empty),0,0,NULL,NULL};const lie_cuda_qwen_serial_cache_markers *markers=m?m:&empty;
    if(!span(markers,sizeof(*markers),_Alignof(lie_cuda_qwen_serial_cache_markers)) || overlap(markers,sizeof(*markers),out,sizeof(*out)) ||
       (markers->opener_count && (!span(markers->openers,(uint64_t)markers->opener_count*4,_Alignof(int32_t)) || overlap(markers->openers,(uint64_t)markers->opener_count*4,out,sizeof(*out)))) ||
       (markers->assistant_count && (!span(markers->assistant,(uint64_t)markers->assistant_count*4,_Alignof(int32_t)) || overlap(markers->assistant,(uint64_t)markers->assistant_count*4,out,sizeof(*out)))))
        return fail(e,LIE_INVALID,"Original engine marker input aliases its output");
    lie_cuda_qwen_serial_cache_sizes cache;TRY(lie_cuda_qwen_serial_cache_plan(host,&o->serial,markers,&cache,e));
    uint64_t bytes=sizeof(lie_cuda_qwen_serial_engine)+((uint64_t)markers->opener_count+markers->assistant_count)*4;
    if(bytes>SIZE_MAX || bytes>=o->serial.resources.metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original engine facade exceeds metadata ceiling");
    lie_cuda_qwen_serial_options serial=o->serial;serial.resources.metadata_budget_bytes-=bytes;
    lie_cuda_qwen_serial_sizes sizes;TRY(lie_cuda_qwen_serial_plan(host,&serial,0,&sizes,e));
    /* Validate the admitted request before State construction. The actual
     * request constructor later validates all exact remaining reservations. */
    if(o->request.abi_version!=1 || o->request.struct_bytes!=sizeof(o->request) || !o->request.maximum_tokens ||
       o->request.maximum_tokens>serial.resources.capacity || o->request.maximum_tokens>UINT32_MAX-16 ||
       o->request.maximum_points>serial.resources.capacity || !(o->request.confidence>=0 && o->request.confidence<=1))
        return fail(e,LIE_INVALID,"Invalid original engine request envelope");
    uint64_t request_bytes=sizeof(lie_cuda_qwen_serial_request)+(uint64_t)o->request.maximum_points*8+(uint64_t)serial.resources.capacity*4;
    uint64_t remaining=serial.resources.metadata_budget_bytes-sizes.metadata_bytes;
    if(cache.metadata_bytes>remaining || request_bytes>remaining-cache.metadata_bytes ||
       cache.kept_peak_metadata_bytes>remaining-cache.metadata_bytes-request_bytes ||
       cache.kept_peak_device_bytes>serial.resources.device_budget_bytes-sizes.device_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original engine cache/request/snapshot envelope exceeds admitted family ceilings");
    if(tables) {
        if(budget<estimate)return fail(e,LIE_INVALID,"Original engine table lock capacity receipt underflows");
        TRY(lie_qwen_ple_pipeline_startup_ready(pipeline,e));
    }
    lie_cuda_qwen_serial_engine *g=calloc(1,(size_t)bytes);if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original engine facade");
    g->options=*o;g->options.serial=serial;g->metadata_bytes=bytes;g->has_markers=m!=NULL;g->markers=*markers;g->marker_ids=(int32_t *)(g+1);
    if(tables) {g->pages_pipeline=pipeline;g->page_budget=budget;g->page_estimate=estimate;}
    g->markers.openers=g->marker_ids;g->markers.assistant=g->marker_ids+markers->opener_count;
    if(markers->opener_count)memcpy(g->marker_ids,markers->openers,(size_t)markers->opener_count*4);
    if(markers->assistant_count)memcpy(g->marker_ids+markers->opener_count,markers->assistant,(size_t)markers->assistant_count*4);
    lie_cuda_qwen_serial *p=NULL;lie_status r=lie_cuda_qwen_serial_create(w,memory,io,pipeline,completion,&serial,&p,e);g->model=p;
    if(!p) {free(g);return r;}p->engine=g;*out=g;
    if(r!=LIE_OK) {g->phase=LIE_QENGINE_FAILED;return r;}g->phase=tables?LIE_QENGINE_PAGES:LIE_QENGINE_GRAPHS;g->active=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_engine_create(lie_cuda_qwen_weights *w,lie_cuda_memory *memory,lie_io *io,
    lie_qwen_ple_pipeline *pipeline,lie_cuda_completion *completion,const lie_cuda_qwen_serial_engine_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,lie_cuda_qwen_serial_engine **out,lie_error *e) {
    return create_engine(w,memory,io,pipeline,completion,o,m,0,0,0,out,e);
}
lie_status lie_cuda_qwen_serial_engine_create_tables(lie_cuda_qwen_weights *w,lie_cuda_memory *memory,lie_io *io,
    lie_qwen_ple_pipeline *pipeline,lie_cuda_completion *completion,const lie_cuda_qwen_serial_engine_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,uint64_t budget,uint64_t estimate,lie_cuda_qwen_serial_engine **out,lie_error *e) {
    return create_engine(w,memory,io,pipeline,completion,o,m,1,budget,estimate,out,e);
}
static lie_status progress(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    if(g->phase==LIE_QENGINE_PAGES) {
        TRY(lie_qwen_ple_pipeline_startup_lock(g->pages_pipeline,g->page_budget,g->page_estimate,e));
        g->phase=LIE_QENGINE_GRAPHS;return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_GRAPHS) {
        if(g->options.graphs)TRY(lie_cuda_qwen_serial_graphs_enable(g->model,e));
        g->phase=LIE_QENGINE_WARM_BEGIN;
        return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_WARM_BEGIN) {
        lie_cuda_qwen_serial_prompt_warm *w=NULL;lie_status r=lie_cuda_qwen_serial_prompt_warm_create(g->model,&w,e);g->warm=w;
        if(r!=LIE_OK)return r;
        g->phase=LIE_QENGINE_WARM;
        return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_WARM) {
        if(g->warm->phase!=LIE_QPW_DONE)return lie_cuda_qwen_serial_prompt_warm_step(g->warm,e);
        g->phase=LIE_QENGINE_WARM_CLOSE;
        return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_WARM_CLOSE) {
        lie_cuda_qwen_serial_prompt_warm *w=g->warm;lie_status r=lie_cuda_qwen_serial_prompt_warm_close(&w,e);g->warm=w;
        if(r!=LIE_OK)return r;
        g->phase=LIE_QENGINE_REQUEST;
        return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_REQUEST) {
        lie_cuda_qwen_serial_request_options o=g->options.request;lie_cuda_qwen_serial_cache_markers m=g->markers;lie_cuda_qwen_serial_request *q=NULL;
        lie_status r=lie_cuda_qwen_serial_request_create(g->model,&o,g->has_markers?&m:NULL,&q,e);g->request=q;
        if(r!=LIE_OK)return r;
        g->phase=LIE_QENGINE_READY;
        g->active=0;
        return LIE_OK;
    }
    if(g->phase==LIE_QENGINE_READY)return lie_cuda_qwen_serial_request_step(g->request,e);
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_engine_step(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    TRY(checked(g,0,e));g->enter=1;lie_status r=progress(g,e);g->enter=0;return r==LIE_OK?r:poison(g,r);
}
lie_status lie_cuda_qwen_serial_engine_begin(lie_cuda_qwen_serial_engine *g,const lie_cuda_qwen_serial_request_input *w,lie_error *e) {
    TRY(checked(g,0,e));if(g->phase!=LIE_QENGINE_READY)return fail(e,LIE_INVALID,"Original serial engine startup is incomplete");
    g->enter=1;lie_status r=lie_cuda_qwen_serial_request_begin(g->request,w,e);g->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_engine_result_get(lie_cuda_qwen_serial_engine *g,lie_cuda_qwen_serial_request_result *out,lie_error *e) {
    TRY(checked(g,0,e));if(g->phase!=LIE_QENGINE_READY)return fail(e,LIE_INVALID,"Original engine has no reply controller");
    g->enter=1;lie_status r=lie_cuda_qwen_serial_request_result_get(g->request,out,e);g->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_engine_release(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    TRY(checked(g,1,e));if(!g->request)return fail(e,LIE_INVALID,"Original engine has no reply to release");
    g->enter=1;lie_status r=lie_cuda_qwen_serial_request_release(g->request,e);g->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_engine_clear_prefixes(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    TRY(checked(g,0,e));
    if(g->phase!=LIE_QENGINE_READY || !g->request || g->request->phase!=LIE_QREQ_IDLE || g->request->borrowed)
        return fail(e,LIE_INVALID,"Original engine prefix clear requires an idle unborrowed reply");
    g->enter=1;lie_status r=lie_cuda_qwen_serial_cache_clear(g->request->cache,e);g->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_engine_snapshot(lie_cuda_qwen_serial_engine *g,lie_cuda_qwen_serial_engine_status *out,lie_error *e) {
    TRY(checked(g,1,e));
    if(!lie_qser_destination(g->model,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_engine_status)))return fail(e,LIE_INVALID,"Invalid original engine status destination");
    lie_cuda_qwen_serial_status model;TRY(lie_cuda_qwen_serial_snapshot(g->model,&model,e));lie_cuda_qwen_serial_engine_status s={.phase=g->phase,
        .model=1,.warm=g->warm!=NULL,.request=g->request!=NULL,.closing=g->closing,.own_metadata_bytes=g->metadata_bytes,
        .family_device_bytes=model.family_device_bytes,.family_pinned_bytes=model.family_pinned_bytes,.total_metadata_bytes=model.family_metadata_bytes+g->metadata_bytes};
    if(g->request) {
        g->enter=1;lie_status r=lie_cuda_qwen_serial_request_snapshot(g->request,&s.reply,e);g->enter=0;TRY(r);
        s.poll_required=s.reply.poll_required;s.io_pending=s.reply.io_pending;s.completion_pending=s.reply.completion_pending;s.io_waiting=s.reply.io_waiting;
    } else {
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(g->model->compute.completion,&cs,e));
        s.poll_required=g->model->phase==LIE_QSER_STAGE || g->model->mtp_phase==LIE_QSER_MTP_STAGE;
        s.io_waiting=g->model->phase==LIE_QSER_PLE;
        s.io_pending=model.io_pending;s.completion_pending=cs.phase==LIE_CUDA_COMPLETION_ARMED;
    }
    *out=s;return LIE_OK;
}
int lie_cuda_qwen_serial_engine_fd(const lie_cuda_qwen_serial_engine *g,uint32_t io,uint32_t kind) {
    return g?(g->request?lie_cuda_qwen_serial_request_fd(g->request,io,kind):lie_cuda_qwen_serial_fd(g->model,io,kind)):-1;
}
static lie_status abort_owned(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    if(g->request)TRY(lie_cuda_qwen_serial_request_abort(g->request,e));
    else if(g->warm)TRY(lie_cuda_qwen_serial_prompt_warm_abort(g->warm,e));else TRY(lie_cuda_qwen_serial_abort(g->model,e));
    g->phase=LIE_QENGINE_FAILED;g->active=0;g->aborted=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_engine_abort(lie_cuda_qwen_serial_engine *g,lie_error *e) {
    TRY(checked(g,1,e));g->enter=1;lie_status r=abort_owned(g,e);g->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_engine_close(lie_cuda_qwen_serial_engine **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original engine handle");
    lie_cuda_qwen_serial_engine *g=*out;
    if(!g)return LIE_OK;
    TRY(checked(g,1,e));
    if(!lie_qser_destination(g->model,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_engine *)) ||
       (g->phase!=LIE_QENGINE_READY && g->phase!=LIE_QENGINE_FAILED))return fail(e,LIE_INVALID,"Original engine close retains startup work");
    if((g->phase==LIE_QENGINE_FAILED || g->model->phase==LIE_QSER_FAILED) && !g->aborted)TRY(lie_cuda_qwen_serial_engine_abort(g,e));
    g->enter=1;lie_cuda_qwen_serial_request *q=g->request;lie_status r=lie_cuda_qwen_serial_request_close(&q,e);g->request=q;
    if(r==LIE_OK) {lie_cuda_qwen_serial_prompt_warm *w=g->warm;r=lie_cuda_qwen_serial_prompt_warm_close(&w,e);g->warm=w;}
    g->enter=0;if(r!=LIE_OK)return r;g->closing=1;g->enter=1;
    lie_cuda_qwen_serial *p=g->model;p->engine=NULL;r=lie_cuda_qwen_serial_close(&p,e);g->model=p;if(p)p->engine=g;
    g->enter=0;if(r!=LIE_OK)return r;free(g);*out=NULL;return LIE_OK;
}
