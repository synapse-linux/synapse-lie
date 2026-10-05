/* SPDX-License-Identifier: MIT */
/* Session ownership only: all numerical state production stays on the GPU. */
#include "cuda_qwen_state_internal.h"
#include "cuda_qwen_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status result(lie_cuda_qwen_state *s,cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    s->status.phase=LIE_QWEN_STATE_FAILED;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA session operation failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status owner(lie_cuda_qwen_state *s,int allow_failed,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing CUDA session state");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA session belongs to another thread");
    int device;lie_status r=result(s,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=s->device)return fail(e,LIE_WRONG_OWNER,"CUDA session belongs to another device");
    if(!allow_failed && s->status.phase==LIE_QWEN_STATE_FAILED)return fail(e,LIE_BACKEND_FAILED,"CUDA session state is poisoned");
    return LIE_OK;
}
static int ticket(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t) { return t.owner==s && t.generation && t.generation==s->status.generation; }
static lie_cuda_span span(lie_cuda_qwen_state *s,lie_qwen_region r) { return r.bytes?(lie_cuda_span){(char*)s->arena+r.offset,r.bytes}:(lie_cuda_span){0}; }
static lie_status zero(lie_cuda_qwen_state *s,lie_qwen_region r,lie_error *e) { return r.bytes?result(s,cudaMemsetAsync(span(s,r).data,0,(size_t)r.bytes,s->stream),e):LIE_OK; }
lie_status lie_cuda_qwen_state_create_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid CUDA session destination");
    lie_qwen_state_layout layout;lie_status r=lie_cuda_qwen_state_layout_reserved(c,o,reserve,&layout,e);if(r!=LIE_OK)return r;
    if(layout.sizes.device_bytes>o->device_budget_bytes || layout.sizes.pinned_bytes>o->pinned_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"CUDA session exceeds state budget");
    int device;cudaError_t ce=cudaGetDevice(&device);if(ce!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine CUDA session device");
    lie_cuda_qwen_state *s=calloc(1,sizeof(*s));if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA session metadata");
    s->config=*c;s->options=*o;s->layout=layout;s->owner=pthread_self();s->device=device;s->status.phase=LIE_QWEN_STATE_FAILED;*out=s;
    cudaStream_t stream=NULL;cudaEvent_t event=NULL;
    r=result(s,cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),e);s->stream=stream;if(r!=LIE_OK)return r;
    r=result(s,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);s->event=event;if(r!=LIE_OK)return r;
    r=result(s,cudaMalloc(&s->arena,(size_t)layout.sizes.device_bytes),e);if(r!=LIE_OK)return r;
    r=result(s,cudaMallocHost((void**)&s->host,(size_t)layout.sizes.pinned_bytes),e);if(r!=LIE_OK)return r;
    memset(s->host,0,(size_t)layout.sizes.pinned_bytes);
    r=zero(s,layout.position,e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<c->layers;++i) {
        lie_qwen_state_layer_layout *l=&layout.layer[i];lie_cuda_qwen_layer_state *v=&s->layer[i];
        for(unsigned j=0;j<2;++j) {
            v->recurrent[j]=span(s,l->recurrent[j]);v->convolution[j]=span(s,l->convolution[j]);
            r=zero(s,l->recurrent[j],e);if(r!=LIE_OK)return r;r=zero(s,l->convolution[j],e);if(r!=LIE_OK)return r;
        }
#define MAP(name) v->name=span(s,l->name)
        MAP(k);MAP(v);MAP(k_scales);MAP(v_scales);MAP(index_keys);MAP(pooled);
#undef MAP
    }
    for(unsigned i=0;i<c->ple_count;++i)for(unsigned j=0;j<2;++j) { s->ple[i].tail[j]=span(s,layout.tail[i][j]);r=zero(s,layout.tail[i][j],e);if(r!=LIE_OK)return r; }
    r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r;
    if(c->ple_count)for(unsigned i=0;i<c->ngram_size-1;++i)s->history[i]=(int32_t)c->ple_eos;
    s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_state_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_cuda_qwen_state **out,lie_error *e) {
    return lie_cuda_qwen_state_create_reserved(c,o,0,out,e);
}
lie_status lie_cuda_qwen_state_cache_capacity(lie_cuda_qwen_state *s,uint32_t *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing physical cache capacity output");
    *out=s->layout.cache_capacity;return LIE_OK;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_state_status *out,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA session snapshot");*out=s->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,lie_cuda_qwen_state_view *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA session view");
    *out=(lie_cuda_qwen_state_view){s->stream,span(s,s->layout.position),span(s,s->layout.ids),span(s,s->layout.rope),s->layer,s->ple,
        (const int32_t*)(s->host+2),s->history,s->status.rows,s->status.current,s->config.ple_count?s->config.ngram_size-1:0};return LIE_OK;
}
lie_status lie_cuda_qwen_state_hold(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA session hold counter exhausted");
    ++s->status.holds;return LIE_OK;
}
lie_status lie_cuda_qwen_state_configuration(lie_cuda_qwen_state *s,const lie_qwen_mlx_config **c,const lie_cuda_qwen_state_options **o,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!c || !o)return fail(e,LIE_INVALID,"Missing CUDA session configuration output");
    *c=&s->config;*o=&s->options;return LIE_OK;
}
lie_status lie_cuda_qwen_state_release(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;
    if(!s->status.holds)return fail(e,LIE_INVALID,"CUDA session has no external hold");
    --s->status.holds;return LIE_OK;
}
lie_status lie_cuda_qwen_state_begin(lie_cuda_qwen_state *s,const int32_t *tokens,uint32_t rows,lie_cuda_qwen_state_ticket *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out || !tokens || !rows || rows>s->options.max_rows || rows>s->options.capacity-s->status.position ||
       s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds || s->status.generation==UINT64_MAX)return fail(e,LIE_INVALID,"CUDA session cannot begin this window");
    for(unsigned i=0;i<rows;++i)if(tokens[i]<0 || (uint32_t)tokens[i]>=s->config.vocab)return fail(e,LIE_INVALID,"Invalid CUDA session token ID");
    memmove(s->host+2,tokens,(size_t)rows*4);
    if(s->config.ple_count) {
        unsigned n=s->config.ngram_size-1;
        for(unsigned j=0;j<n;++j) { unsigned at=rows+j;s->candidate_history[j]=at<n?s->history[at]:((int32_t*)(s->host+2))[at-n]; }
    }
    s->host[0]=s->status.position;s->host[1]=UINT32_MAX;s->status.rows=rows;s->status.cancelled=0;s->status.numerical_status=UINT32_MAX;
    ++s->status.generation;*out=(lie_cuda_qwen_state_ticket){s,s->status.generation};s->status.phase=LIE_QWEN_STATE_ACTIVE;
    r=result(s,cudaMemcpyAsync(span(s,s->layout.position).data,s->host,4,cudaMemcpyHostToDevice,s->stream),e);if(r!=LIE_OK)return r;
    return result(s,cudaMemcpyAsync(span(s,s->layout.ids).data,s->host+2,(size_t)rows*4,cudaMemcpyHostToDevice,s->stream),e);
}
lie_status lie_cuda_qwen_state_cancel(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase==LIE_QWEN_STATE_IDLE)return fail(e,LIE_INVALID,"Inactive CUDA session ticket");
    s->status.cancelled=1;return LIE_OK;
}
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_span status,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase!=LIE_QWEN_STATE_ACTIVE || (status.data?status.bytes!=4 || (uintptr_t)status.data%4:status.bytes!=0))return fail(e,LIE_INVALID,"Invalid CUDA session completion");
    r=lie_qwen_cycle_seal(s,status,e);if(r!=LIE_OK)return r;
    if(status.data) { r=result(s,cudaMemcpyAsync(s->host+1,status.data,4,cudaMemcpyDeviceToHost,s->stream),e);if(r!=LIE_OK)return r; }
    else s->status.cancelled=1;
    r=result(s,cudaEventRecord(s->event,s->stream),e);if(r!=LIE_OK)return r;s->status.phase=LIE_QWEN_STATE_SEALED;return LIE_OK;
}
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t *done,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!done || !ticket(s,t) || !(s->status.phase==LIE_QWEN_STATE_SEALED || s->status.phase==LIE_QWEN_STATE_READY || s->status.phase==LIE_QWEN_STATE_COMMITTING))return fail(e,LIE_INVALID,"CUDA session has no sealed completion");
    if(s->status.phase==LIE_QWEN_STATE_COMMITTING)return lie_qwen_cycle_poll(s,done,e);
    if(s->status.phase==LIE_QWEN_STATE_SEALED) {
        cudaError_t ce=cudaEventQuery(s->event);if(ce==cudaErrorNotReady) { *done=0;return LIE_OK; }
        r=result(s,ce,e);if(r!=LIE_OK)return r;
        r=lie_qwen_cycle_poll(s,done,e);if(r!=LIE_OK || !*done)return r;
        s->status.numerical_status=s->host[1];s->status.phase=LIE_QWEN_STATE_READY;
    }
    *done=1;return LIE_OK;
}
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t accept,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase!=LIE_QWEN_STATE_READY || s->status.holds || accept>1)return fail(e,LIE_INVALID,"CUDA session cannot resolve this window");
    if(accept) {
        if(s->status.cancelled)return fail(e,LIE_CANCELLED,"CUDA session window was cancelled");
        if(s->status.numerical_status)return fail(e,LIE_BACKEND_FAILED,"CUDA session candidate failed numerical validation");
    }
    uint32_t async=0;r=lie_qwen_cycle_resolve(s,accept,&async,e);if(r!=LIE_OK || async)return r;
    if(accept) {
        s->status.position+=s->status.rows;s->status.current^=1u;memcpy(s->history,s->candidate_history,sizeof(s->history));
    }
    s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_state_close(lie_cuda_qwen_state **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing CUDA session handle");
    lie_cuda_qwen_state *s=*handle;if(!s)return LIE_OK;
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;
    if(s->status.holds || !(s->status.phase==LIE_QWEN_STATE_IDLE || s->status.phase==LIE_QWEN_STATE_FAILED))return fail(e,LIE_INVALID,"CUDA session still has active consumers");
    s->status.phase=LIE_QWEN_STATE_FAILED;
    if(s->stream) { r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r; }
    r=lie_qwen_cycle_close(s,e);if(r!=LIE_OK)return r;
    if(s->arena) { r=result(s,cudaFree(s->arena),e);if(r!=LIE_OK)return r;s->arena=NULL; }
    if(s->host) { r=result(s,cudaFreeHost(s->host),e);if(r!=LIE_OK)return r;s->host=NULL; }
    if(s->event) { r=result(s,cudaEventDestroy(s->event),e);if(r!=LIE_OK)return r;s->event=NULL; }
    if(s->stream) { r=result(s,cudaStreamDestroy(s->stream),e);if(r!=LIE_OK)return r;s->stream=NULL; }
    free(s);*handle=NULL;return LIE_OK;
}
