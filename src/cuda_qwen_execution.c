/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen_execution.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_qwen_execution {
    pthread_t owner;lie_cuda_qwen_session *session;lie_io *io;lie_qwen_ple_pipeline *pipeline;
    uint32_t ple_count,device_sampling,vocab,capacity,max_rows,reusable,retired;
};
static lie_status fail(lie_error *e,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return LIE_BACKEND_FAILED; }
static lie_execution_phase map(lie_cuda_qwen_session_phase p) {
    switch(p) {
        case LIE_QWEN_SESSION_IDLE:return LIE_EXECUTION_IDLE;
        case LIE_QWEN_SESSION_RUNNABLE:return LIE_EXECUTION_RUNNABLE;
        case LIE_QWEN_SESSION_WAIT_IO:return LIE_EXECUTION_WAIT_IO;
        case LIE_QWEN_SESSION_WAIT_GPU:return LIE_EXECUTION_WAIT_DEVICE;
        case LIE_QWEN_SESSION_READY:return LIE_EXECUTION_READY;
        default:return LIE_EXECUTION_FAILED;
    }
}
static lie_status snapshot(void *ctx,lie_execution_state *out,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;
    if(!pthread_equal(x->owner,pthread_self()))return LIE_WRONG_OWNER;
    if(!x->session || x->retired) { *out=(lie_execution_state){.phase=LIE_EXECUTION_RETIRED};return LIE_OK; }
    lie_cuda_qwen_session_status s;lie_status r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;
    *out=(lie_execution_state){map(s.phase),s.outcome,s.generation,s.position,s.rows,s.error};return LIE_OK;
}
static lie_cuda_qwen_session_ticket ticket(lie_cuda_qwen_execution *x,uint64_t t) { return (lie_cuda_qwen_session_ticket){x->session,t}; }
static lie_status begin(void *ctx,const int32_t *ids,uint32_t rows,uint32_t mode,uint64_t *out,uint32_t *accepted,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;
    if(x->retired || mode>LIE_EXECUTION_PREFILL_STATE)return LIE_INVALID;
    uint32_t session_mode=mode==LIE_EXECUTION_PREFILL_STATE?LIE_QWEN_SESSION_PREFILL_STATE:mode==LIE_EXECUTION_PREFILL?LIE_QWEN_SESSION_PREFILL:LIE_QWEN_SESSION_DECODE;
    lie_status r=lie_cuda_qwen_session_admit(x->session,0,accepted,e);if(r!=LIE_OK || !*accepted)return r;
    lie_cuda_qwen_session_ticket t;r=lie_cuda_qwen_session_begin(x->session,ids,rows,session_mode,&t,e);
    if(r==LIE_OK) { *out=t.generation;*accepted=1; }return r;
}
static lie_status begin_next(void *ctx,const int32_t *ids,uint32_t rows,uint32_t mode,const int32_t *next,uint32_t next_rows,uint64_t *out,uint32_t *accepted,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;if(x->retired || mode>LIE_EXECUTION_PREFILL_STATE)return LIE_INVALID;
    uint32_t session_mode=mode==LIE_EXECUTION_PREFILL_STATE?LIE_QWEN_SESSION_PREFILL_STATE:mode==LIE_EXECUTION_PREFILL?LIE_QWEN_SESSION_PREFILL:LIE_QWEN_SESSION_DECODE;
    lie_status r=lie_cuda_qwen_session_admit(x->session,next_rows!=0,accepted,e);if(r!=LIE_OK || !*accepted)return r;
    lie_cuda_qwen_session_ticket t;r=lie_cuda_qwen_session_begin_next(x->session,ids,rows,session_mode,next,next_rows,&t,e);
    if(r==LIE_OK) { *out=t.generation;*accepted=1; }return r;
}
static lie_status advance(void *ctx,uint64_t t,lie_error *e) { lie_cuda_qwen_execution *x=ctx;return lie_cuda_qwen_session_advance(x->session,ticket(x,t),e); }
static lie_status cancel(void *ctx,uint64_t t,lie_error *e) { lie_cuda_qwen_execution *x=ctx;return lie_cuda_qwen_session_cancel(x->session,ticket(x,t),e); }
static lie_status logits(void *ctx,uint64_t t,lie_execution_logits *out,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;
    if(x->device_sampling) {
        const int32_t *p;lie_status r=lie_cuda_qwen_session_token(x->session,ticket(x,t),&p,e);
        if(r==LIE_OK)*out=(lie_execution_logits){p,1,LIE_LOGITS_TOKEN};
        return r;
    }
    const uint16_t *p;uint32_t n;lie_status r=lie_cuda_qwen_session_logits(x->session,ticket(x,t),&p,&n,e);
    if(r==LIE_OK)*out=(lie_execution_logits){p,n,LIE_LOGITS_BF16};
    return r;
}
static lie_status sampling(void *ctx,const lie_sampling *o,uint32_t *selected,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;uint32_t device;lie_status r=lie_cuda_qwen_session_sampling(x->session,o,&device,e);
    if(r==LIE_OK) { x->device_sampling=device;*selected=device; }return r;
}
static lie_status prepare(void *ctx,uint32_t prompt,uint32_t outputs,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;if(x->retired)return LIE_INVALID;
    return lie_cuda_qwen_session_prepare_prompt(x->session,prompt,outputs,e);
}
static lie_status resolve(void *ctx,uint64_t t,uint32_t accept,lie_error *e) { lie_cuda_qwen_execution *x=ctx;return lie_cuda_qwen_session_resolve(x->session,ticket(x,t),accept,e); }
static int descriptor(void *ctx,unsigned kind) { return lie_cuda_qwen_session_fd(((lie_cuda_qwen_execution*)ctx)->session,kind); }
static lie_status retire(void *ctx,uint32_t *done,lie_execution_phase *wait,lie_error *e) {
    lie_cuda_qwen_execution *x=ctx;if(!pthread_equal(x->owner,pthread_self()))return LIE_WRONG_OWNER;
    *done=0;*wait=LIE_EXECUTION_RUNNABLE;
    if(!x->session || x->retired) { *done=1;return LIE_OK; }
    lie_cuda_qwen_session_status s;lie_status r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;
    if(s.phase!=LIE_QWEN_SESSION_IDLE && s.phase!=LIE_QWEN_SESSION_FAILED && s.phase!=LIE_QWEN_SESSION_READY) {
        if(!s.cancelled) { r=lie_cuda_qwen_session_cancel(x->session,ticket(x,s.generation),e);if(r!=LIE_OK)return r; }
        r=lie_cuda_qwen_session_advance(x->session,ticket(x,s.generation),e);if(r!=LIE_OK)return r;
        r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;
        if(s.phase!=LIE_QWEN_SESSION_READY && s.phase!=LIE_QWEN_SESSION_IDLE && s.phase!=LIE_QWEN_SESSION_FAILED) { *wait=map(s.phase);return LIE_OK; }
    }
    if(s.phase==LIE_QWEN_SESSION_READY) { r=lie_cuda_qwen_session_resolve(x->session,ticket(x,s.generation),0,e);if(r!=LIE_OK)return r; }
    r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;
    r=x->reusable && s.phase!=LIE_QWEN_SESSION_FAILED?lie_cuda_qwen_session_recycle(x->session,e):lie_cuda_qwen_session_close(&x->session,e);
    if(r==LIE_INVALID) { r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;if(s.pending_io) { *wait=LIE_EXECUTION_WAIT_IO;return LIE_OK; }return fail(e,"Qwen generation retirement remains active"); }
    if(r==LIE_OK) { x->retired=1;x->device_sampling=0;*done=1; }
    return r;
}
size_t lie_cuda_qwen_execution_storage(void) { return sizeof(lie_cuda_qwen_execution); }
static lie_status create(lie_cuda_qwen_weights *weights,lie_io *io,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_execution **out,lie_execution *binding,uint32_t original,lie_qwen_ple_pipeline *pipeline,lie_execution_prompt_window *window,uint32_t reserve,lie_cuda_memory *memory,lie_error *e) {
    if(!out || *out || !binding || !o)return LIE_INVALID;
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(weights);const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);if(!c)return LIE_INVALID;
    lie_cuda_qwen_execution *x=calloc(1,sizeof(*x));if(!x)return LIE_RESOURCE_LIMIT;
    x->owner=pthread_self();x->io=io;x->pipeline=pipeline;x->ple_count=c->ple_count;x->vocab=c->vocab;x->capacity=o->capacity;x->max_rows=o->max_rows;*out=x;
    lie_status r=memory?lie_cuda_qwen_session_ahead_dynamic_create_shared_reserved(weights,io,pipeline,o,reserve,memory,&x->session,e):
        original==2?lie_cuda_qwen_session_ahead_dynamic_create_reserved(weights,io,pipeline,o,reserve,&x->session,e):
        pipeline?lie_cuda_qwen_session_ahead_create_reserved(weights,io,pipeline,o,reserve,&x->session,e):original?lie_cuda_qwen_session_cycle_create(weights,io,o,&x->session,e):lie_cuda_qwen_session_create(weights,io,o,&x->session,e);if(r!=LIE_OK)return r;
    *binding=(lie_execution){LIE_EXECUTION_ABI,sizeof(lie_execution),c->vocab,o->capacity,o->max_rows,x,io,snapshot,begin,advance,cancel,logits,resolve,retire,descriptor,sampling};
    if(window)*window=(lie_execution_prompt_window){LIE_EXECUTION_PROMPT_WINDOW_ABI,sizeof(*window),x,lie_qwen_ple_pipeline_wake(pipeline),begin_next};
    return LIE_OK;
}
lie_status lie_cuda_qwen_execution_create(lie_cuda_qwen_weights *w,lie_io *io,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_execution **out,lie_execution *binding,lie_error *e){return create(w,io,o,out,binding,0,NULL,NULL,0,NULL,e);}
lie_status lie_cuda_qwen_execution_cycle_create(lie_cuda_qwen_weights *w,lie_io *io,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_execution **out,lie_execution *binding,lie_error *e){return create(w,io,o,out,binding,1,NULL,NULL,0,NULL,e);}
lie_status lie_cuda_qwen_execution_ahead_create(lie_cuda_qwen_weights *w,lie_io *io,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_execution **out,lie_execution *binding,lie_execution_prompt_window *window,lie_error *e) {
    if(!p || !window)return LIE_INVALID;
    return create(w,io,o,out,binding,1,p,window,0,NULL,e);
}
lie_status lie_cuda_qwen_execution_ahead_create_reserved(lie_cuda_qwen_weights *w,lie_io *io,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_execution **out,lie_execution *binding,lie_execution_prompt_window *window,lie_error *e) {
    if(!p || !window)return LIE_INVALID;
    return create(w,io,o,out,binding,1,p,window,reserve,NULL,e);
}
lie_status lie_cuda_qwen_execution_ahead_dynamic_create_reserved(lie_cuda_qwen_weights *w,lie_io *io,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_execution **out,lie_execution *binding,lie_execution_prompt_window *window,lie_execution_admission *admission,lie_error *e) {
    if(!p || !window || !admission)return LIE_INVALID;
    lie_status r=create(w,io,o,out,binding,2,p,window,reserve,NULL,e);
    if(r==LIE_OK)*admission=(lie_execution_admission){LIE_EXECUTION_ADMISSION_ABI,sizeof(*admission),(*out),prepare};
    return r;
}
lie_status lie_cuda_qwen_execution_cache_snapshot(lie_cuda_qwen_execution *x,lie_cuda_qwen_cache_status *out,lie_error *e) {
    if(!x || !x->session)return LIE_INVALID;
    if(!pthread_equal(x->owner,pthread_self()))return LIE_WRONG_OWNER;
    return lie_cuda_qwen_session_cache_snapshot(x->session,out,e);
}
lie_status lie_cuda_qwen_execution_ahead_reusable_create_reserved(lie_cuda_qwen_weights *w,lie_io *io,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_qwen_execution **out,lie_execution *binding,lie_execution_prompt_window *window,lie_execution_admission *admission,lie_error *e) {
    lie_status r=lie_cuda_qwen_execution_ahead_dynamic_create_reserved(w,io,p,o,reserve,out,binding,window,admission,e);
    if(r==LIE_OK)(*out)->reusable=1;
    return r;
}
lie_status lie_cuda_qwen_execution_ahead_reusable_create_shared_reserved(lie_cuda_qwen_weights *w,lie_io *io,lie_qwen_ple_pipeline *p,const lie_cuda_qwen_session_options *o,uint32_t reserve,lie_cuda_memory *memory,lie_cuda_qwen_execution **out,lie_execution *binding,lie_execution_prompt_window *window,lie_execution_admission *admission,lie_error *e) {
    if(!p || !window || !admission || !memory)return LIE_INVALID;
    lie_status r=create(w,io,o,out,binding,2,p,window,reserve,memory,e);
    if(r==LIE_OK) { (*out)->reusable=1;*admission=(lie_execution_admission){LIE_EXECUTION_ADMISSION_ABI,sizeof(*admission),(*out),prepare}; }
    return r;
}
lie_status lie_cuda_qwen_execution_rebind(lie_cuda_qwen_execution *x,lie_execution *binding,lie_execution_prompt_window *window,lie_execution_admission *admission,lie_error *e) {
    if(!x || !binding || !window || !admission)return LIE_INVALID;
    if(!pthread_equal(x->owner,pthread_self()))return LIE_WRONG_OWNER;
    if(!x->reusable || !x->retired || !x->session)return LIE_INVALID;
    lie_cuda_qwen_session_status s;lie_status r=lie_cuda_qwen_session_snapshot(x->session,&s,e);if(r!=LIE_OK)return r;
    if(s.phase!=LIE_QWEN_SESSION_IDLE || s.position || s.rows || s.pending_io || s.borrowed_io)return LIE_INVALID;
    *binding=(lie_execution){LIE_EXECUTION_ABI,sizeof(*binding),x->vocab,x->capacity,x->max_rows,x,x->io,snapshot,begin,advance,cancel,logits,resolve,retire,descriptor,sampling};
    *window=(lie_execution_prompt_window){LIE_EXECUTION_PROMPT_WINDOW_ABI,sizeof(*window),x,lie_qwen_ple_pipeline_wake(x->pipeline),begin_next};
    *admission=(lie_execution_admission){LIE_EXECUTION_ADMISSION_ABI,sizeof(*admission),x,prepare};
    x->retired=0;return LIE_OK;
}
lie_status lie_cuda_qwen_execution_close(lie_cuda_qwen_execution **handle,lie_error *e) {
    if(!handle)return LIE_INVALID;
    lie_cuda_qwen_execution *x=*handle;if(!x)return LIE_OK;
    if(!pthread_equal(x->owner,pthread_self()))return LIE_WRONG_OWNER;
    lie_status r=lie_cuda_qwen_session_close(&x->session,e);if(r!=LIE_OK)return r;free(x);*handle=NULL;return LIE_OK;
}
