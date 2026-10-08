/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original two-layer event ordering from TensorFold qwen4_exp/cuda/weights.py
 * at 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * Bounded C17 ownership, failure retention and metrics are LIE-owned. */
#include "lie/cuda_weight_window.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_weight_window {
    pthread_t owner;
    lie_cuda_memory *memory;
    void *stream;
    cudaEvent_t events[2];
    uint32_t count,layer_open,pinned,failed;
    uint64_t submitted,waits;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static lie_status cuda_error(cudaError_t code,lie_error *e) {
    return code==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static lie_status check(lie_cuda_weight_window *p,uint32_t allow_failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original CUDA weight window");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA weight window belongs to another thread");
    if(p->pinned) {
        lie_cuda_memory_status state;lie_status s=lie_cuda_memory_snapshot(p->memory,&state,e);if(s!=LIE_OK)return s;
    }
    if(!allow_failed && p->failed)return fail(e,LIE_BACKEND_FAILED,"Original CUDA weight window is poisoned");
    return LIE_OK;
}
size_t lie_cuda_weight_window_storage(void) {return sizeof(lie_cuda_weight_window);}
lie_status lie_cuda_weight_window_create(lie_cuda_memory *memory,uint64_t budget,lie_cuda_weight_window **out,lie_error *e) {
    if(!memory || !out || *out)return fail(e,LIE_INVALID,"Invalid original CUDA weight window parent or destination");
    if(sizeof(lie_cuda_weight_window)>budget)return fail(e,LIE_RESOURCE_LIMIT,"Original CUDA weight window metadata exceeds budget");
    lie_cuda_weight_window *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original CUDA weight window");
    p->owner=pthread_self();p->memory=memory;p->failed=1;*out=p;
    lie_status s=lie_cuda_memory_pin(memory,&p->stream,e);if(s!=LIE_OK)return s;
    p->pinned=1;p->failed=0;return LIE_OK;
}
lie_status lie_cuda_weight_window_before_layer(lie_cuda_weight_window *p,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->layer_open || p->submitted==UINT64_MAX)return fail(e,LIE_INVALID,"Original CUDA weight window has an open or exhausted layer");
    if(p->count==2) {
        s=cuda_error(cudaEventSynchronize(p->events[0]),e);if(s!=LIE_OK)goto failed;
        ++p->waits;
        s=cuda_error(cudaEventDestroy(p->events[0]),e);if(s!=LIE_OK)goto failed;
        p->events[0]=p->events[1];p->events[1]=NULL;--p->count;
    }
    p->layer_open=1;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_weight_window_after_layer(lie_cuda_weight_window *p,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!p->layer_open || p->count>=2 || p->events[p->count])
        return fail(e,LIE_INVALID,"Original CUDA weight window requires an admitted layer");
    s=cuda_error(cudaEventCreateWithFlags(p->events+p->count,cudaEventDisableTiming),e);if(s!=LIE_OK)goto failed;
    s=cuda_error(cudaEventRecord(p->events[p->count],(cudaStream_t)p->stream),e);if(s!=LIE_OK)goto failed;
    ++p->count;++p->submitted;p->layer_open=0;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_weight_window_snapshot(lie_cuda_weight_window *p,lie_cuda_weight_window_state *out,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing original CUDA weight window state destination");
    *out=(lie_cuda_weight_window_state){.queued_layers=p->count,.retained_events=(p->events[0]!=NULL)+(p->events[1]!=NULL),
        .layer_open=p->layer_open,.failed=p->failed,.submitted_layers=p->submitted,.oldest_waits=p->waits,.metadata_bytes=sizeof(*p)};
    return LIE_OK;
}
lie_status lie_cuda_weight_window_finish(lie_cuda_weight_window **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original CUDA weight window finish handle");
    lie_cuda_weight_window *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->layer_open)return fail(e,LIE_INVALID,"Original CUDA weight window has an unrecorded layer");
    for(unsigned i=0;i<2;++i)if(p->events[i]) {
        s=cuda_error(cudaEventDestroy(p->events[i]),e);if(s!=LIE_OK)goto failed;p->events[i]=NULL;
    }
    p->count=0;
    if(p->pinned) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)goto failed;p->pinned=0;}
    free(p);*out=NULL;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_weight_window_close(lie_cuda_weight_window **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original CUDA weight window close handle");
    lie_cuda_weight_window *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(p->pinned) {
        s=cuda_error(cudaStreamSynchronize((cudaStream_t)p->stream),e);if(s!=LIE_OK)goto failed;
    }
    for(unsigned i=0;i<2;++i)if(p->events[i]) {
        s=cuda_error(cudaEventDestroy(p->events[i]),e);if(s!=LIE_OK)goto failed;p->events[i]=NULL;
    }
    p->count=p->layer_open=0;
    if(p->pinned) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)goto failed;p->pinned=0;}
    free(p);*out=NULL;return LIE_OK;
failed:p->failed=1;return s;
}
