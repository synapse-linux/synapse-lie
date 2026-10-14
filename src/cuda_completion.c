/* SPDX-License-Identifier: MIT */
#include "lie/cuda_completion.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_completion {
    pthread_t owner;int device;void *stream,*event;lie_wake *wake;lie_cuda_completion_state state;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r; }
static lie_status result(lie_cuda_completion *c,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    c->state.phase=LIE_CUDA_COMPLETION_FAILED;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA completion operation failed: %s",cudaGetErrorString(ce));
    return LIE_BACKEND_FAILED;
}
static lie_status check(lie_cuda_completion *c,int failed,lie_error *e) {
    if(!c)return fail(e,LIE_INVALID,"Missing CUDA completion bridge");
    if(!pthread_equal(c->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA completion belongs to another thread");
    int d;lie_status r=result(c,cudaGetDevice(&d),e);if(r!=LIE_OK)return r;
    if(d!=c->device)return fail(e,LIE_WRONG_OWNER,"CUDA completion belongs to another device");
    if(!failed && c->state.phase==LIE_CUDA_COMPLETION_FAILED)return fail(e,LIE_BACKEND_FAILED,"CUDA completion bridge is poisoned");
    return LIE_OK;
}
static int match(lie_cuda_completion *c,lie_cuda_completion_ticket t) { return t.owner==c && t.generation && t.generation==c->state.generation; }
static uint64_t add(uint64_t a,uint64_t b) { return UINT64_MAX-a<b?UINT64_MAX:a+b; }
static void notify(void *p) { lie_wake_signal(p); }
size_t lie_cuda_completion_storage(void) { return sizeof(lie_cuda_completion)+lie_wake_storage(); }
lie_status lie_cuda_completion_create(void *stream,const lie_wake_options *o,lie_cuda_completion **out,lie_error *e) {
    if(!stream || !o || !out || *out || !o->watchdog_ms || o->watchdog_ms>1000)return fail(e,LIE_INVALID,"Invalid CUDA completion destination");
    if(o->memory_budget_bytes<lie_cuda_completion_storage())return fail(e,LIE_RESOURCE_LIMIT,"CUDA completion exceeds metadata budget");
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine CUDA completion device");
    lie_cuda_completion *c=calloc(1,sizeof(*c));if(!c)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA completion metadata");
    c->owner=pthread_self();c->device=device;c->stream=stream;c->state.phase=LIE_CUDA_COMPLETION_FAILED;*out=c;
    lie_wake_options w=*o;w.memory_budget_bytes-=sizeof(*c);lie_status r=lie_wake_create(&w,&c->wake,e);if(r!=LIE_OK)return r;
    cudaEvent_t event=NULL;r=result(c,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);c->event=event;if(r!=LIE_OK)return r;
    c->state.phase=LIE_CUDA_COMPLETION_IDLE;return LIE_OK;
}
lie_status lie_cuda_completion_arm(lie_cuda_completion *c,lie_cuda_completion_ticket *out,lie_error *e) {
    lie_status r=check(c,0,e);if(r!=LIE_OK)return r;
    if(!out || c->state.phase!=LIE_CUDA_COMPLETION_IDLE || c->state.generation==UINT64_MAX)return fail(e,LIE_INVALID,"CUDA completion cannot arm");
    r=lie_wake_arm(c->wake,1,e);if(r!=LIE_OK) { c->state.phase=LIE_CUDA_COMPLETION_FAILED;return r; }
    c->state.phase=LIE_CUDA_COMPLETION_ARMED;++c->state.generation;*out=(lie_cuda_completion_ticket){c,c->state.generation};
    r=result(c,cudaEventRecord(c->event,c->stream),e);if(r!=LIE_OK)return r;
    return result(c,cudaLaunchHostFunc(c->stream,notify,c->wake),e);
}
int lie_cuda_completion_fd(const lie_cuda_completion *c,unsigned kind) { return c?lie_wake_fd(c->wake,kind):-1; }
lie_status lie_cuda_completion_observe(lie_cuda_completion *c,lie_cuda_completion_ticket t,uint32_t *done,lie_error *e) {
    lie_status r=check(c,0,e);if(r!=LIE_OK)return r;
    if(!done || !match(c,t) || !(c->state.phase==LIE_CUDA_COMPLETION_ARMED || c->state.phase==LIE_CUDA_COMPLETION_READY))return fail(e,LIE_INVALID,"CUDA completion ticket is inactive");
    *done=0;lie_wake_events ev={0};r=lie_wake_drain(c->wake,&ev,e);
    c->state.notifications=add(c->state.notifications,ev.notifications);c->state.watchdog_ticks=add(c->state.watchdog_ticks,ev.watchdog_ticks);
    if(r!=LIE_OK) { c->state.phase=LIE_CUDA_COMPLETION_FAILED;return r; }
    if(c->state.phase==LIE_CUDA_COMPLETION_ARMED) {
        c->state.queries=add(c->state.queries,1);cudaError_t ce=cudaEventQuery(c->event);
        if(ce==cudaErrorNotReady)return LIE_OK;
        r=result(c,ce,e);if(r!=LIE_OK)return r;
        r=lie_wake_arm(c->wake,0,e);if(r!=LIE_OK) { c->state.phase=LIE_CUDA_COMPLETION_FAILED;return r; }
        c->state.phase=LIE_CUDA_COMPLETION_READY;++c->state.completed;
    }
    *done=1;return LIE_OK;
}
lie_status lie_cuda_completion_snapshot(lie_cuda_completion *c,lie_cuda_completion_state *out,lie_error *e) {
    lie_status r=check(c,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA completion snapshot");*out=c->state;return LIE_OK;
}
lie_status lie_cuda_completion_retire(lie_cuda_completion *c,lie_cuda_completion_ticket t,lie_error *e) {
    lie_status r=check(c,0,e);if(r!=LIE_OK)return r;
    if(!match(c,t) || c->state.phase!=LIE_CUDA_COMPLETION_READY)return fail(e,LIE_INVALID,"CUDA completion is not ready for retirement");
    c->state.phase=LIE_CUDA_COMPLETION_IDLE;return LIE_OK;
}
lie_status lie_cuda_completion_stream(lie_cuda_completion *c,void **out,lie_error *e) {
    lie_status r=check(c,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA completion queue output");
    *out=c->stream;return LIE_OK;
}
lie_status lie_cuda_completion_close(lie_cuda_completion **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing CUDA completion handle");
    lie_cuda_completion *c=*handle;if(!c)return LIE_OK;lie_status r=check(c,1,e);if(r!=LIE_OK)return r;
    if(!(c->state.phase==LIE_CUDA_COMPLETION_IDLE || c->state.phase==LIE_CUDA_COMPLETION_FAILED))return fail(e,LIE_INVALID,"CUDA completion still has a pending result");
    c->state.phase=LIE_CUDA_COMPLETION_FAILED;r=result(c,cudaStreamSynchronize(c->stream),e);if(r!=LIE_OK)return r;
    if(c->event) { r=result(c,cudaEventDestroy(c->event),e);if(r!=LIE_OK)return r;c->event=NULL; }
    if(c->wake) { r=lie_wake_close(&c->wake,e);if(r!=LIE_OK)return r; }
    free(c);*handle=NULL;return LIE_OK;
}
