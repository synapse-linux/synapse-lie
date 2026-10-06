/* SPDX-License-Identifier: MIT */
/* Complete original window resource owner; no CPU numerical model forward. */
#include "cuda_qwen_buffers_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r; }
static lie_status result(lie_cuda_qwen_buffers *b,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    b->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
}
static lie_status check(lie_cuda_qwen_buffers *b,uint32_t allow_failed,lie_error *e) {
    if(!b)return fail(e,LIE_INVALID,"Missing original Qwen buffers");
    if(!pthread_equal(b->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Qwen buffers belong to another thread");
    int device;lie_status r=result(b,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=b->device)return fail(e,LIE_WRONG_OWNER,"Qwen buffers belong to another device");
    if(!allow_failed && (b->failed || b->closing))return fail(e,LIE_BACKEND_FAILED,"Original Qwen buffers are poisoned or closing");
    return LIE_OK;
}
static int destination(lie_cuda_qwen_buffers *b,const void *out,size_t bytes,size_t alignment) {
    uintptr_t p=(uintptr_t)out,owner=(uintptr_t)b;
    if(!p || p%alignment || bytes>UINTPTR_MAX-p || (p<owner+sizeof(*b) && owner<p+bytes))return 0;
    for(uint32_t i=0;i<LIE_QWB_COUNT;++i)if(b->tensors[i].data) {
        uintptr_t q=(uintptr_t)b->tensors[i].data;uint64_t n=b->layout.tensors[i].allocation_bytes;
        if(p<q+n && q<p+bytes)return 0;
    }
    return 1;
}
lie_status lie_cuda_qwen_buffers_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_options *o,lie_cuda_memory *m,lie_cuda_qwen_buffers **out,lie_error *e) {
    if(!m || !out || *out)return fail(e,LIE_INVALID,"Invalid original Qwen buffers destination");
    lie_cuda_qwen_buffers_layout l;lie_status r=lie_cuda_qwen_buffers_plan(c,o,&l,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine original Qwen buffer device");
    lie_cuda_qwen_buffers *b=calloc(1,sizeof(*b));if(!b)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original Qwen buffer metadata");
    b->owner=pthread_self();b->device=device;b->layout=l;b->failed=1;b->memory=m;*out=b;
    r=lie_cuda_memory_pin(m,&b->stream,e);if(r!=LIE_OK)return r;
    b->memory_pinned=1;
    for(uint32_t i=0;i<LIE_QWB_COUNT;++i) {
        const lie_cuda_qwen_buffer_tensor *s=&l.tensors[i];
        if(i==LIE_QWB_H) { cudaEvent_t event=NULL;r=result(b,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);b->staged_event=event;if(r!=LIE_OK)return r; }
        if(!s->allocation_bytes)continue;
        void *p=NULL;
        r=s->pinned?result(b,cudaMallocHost(&p,(size_t)s->allocation_bytes),e):lie_cuda_memory_allocate(m,s->allocation_bytes,&p,e);
        b->tensors[i]=(lie_cuda_span){p,p?s->bytes:0};if(r!=LIE_OK)return r;
        if(s->pinned) { if(s->initialization==LIE_QWB_ZERO)memset(p,0,(size_t)s->bytes); }
        else if(s->initialization==LIE_QWB_ZERO) { r=result(b,cudaMemsetAsync(p,0,(size_t)s->allocation_bytes,b->stream),e);if(r!=LIE_OK)return r; }
        else if(s->initialization==LIE_QWB_WINDOW_INDICES) { r=lie_cuda_qwen_buffer_windows_enqueue(b->tensors[i],s->shape[0],s->shape[1],b->stream,e);if(r!=LIE_OK)return r; }
    }
    b->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_hold(lie_cuda_qwen_buffers *b,lie_cuda_qwen_buffers_view *out,lie_error *e) {
    lie_status r=check(b,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing original Qwen buffer loan output");
    if(!destination(b,out,sizeof(*out),_Alignof(lie_cuda_qwen_buffers_view)))return fail(e,LIE_INVALID,"Invalid or overlapping original Qwen buffer loan output");
    if(b->holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original Qwen buffer hold counter exhausted");
    lie_cuda_qwen_buffers_view v={.layout=&b->layout,.stream=b->stream,.staged_event=b->staged_event,
        .moe_counts_backing={b->tensors[LIE_QWB_MOE_COUNTS].data,b->layout.tensors[LIE_QWB_MOE_COUNTS].allocation_bytes}};
    memcpy(v.tensors,b->tensors,sizeof(v.tensors));++b->holds;*out=v;return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_release(lie_cuda_qwen_buffers *b,lie_error *e) {
    lie_status r=check(b,1,e);if(r!=LIE_OK)return r;
    if(!b->holds)return fail(e,LIE_INVALID,"Original Qwen buffers have no hold");
    --b->holds;return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_snapshot(lie_cuda_qwen_buffers *b,lie_cuda_qwen_buffers_status *out,lie_error *e) {
    lie_status r=check(b,1,e);if(r!=LIE_OK)return r;
    if(!destination(b,out,sizeof(*out),_Alignof(lie_cuda_qwen_buffers_status)))return fail(e,LIE_INVALID,"Invalid or overlapping original Qwen buffer status output");
    lie_cuda_qwen_buffers_status s={.holds=b->holds,.failed=b->failed,.closing=b->closing};
    for(uint32_t i=0;i<LIE_QWB_COUNT;++i)if(b->tensors[i].data) { if(b->layout.tensors[i].pinned)++s.pinned_allocations;else ++s.device_allocations; }
    *out=s;return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_close(lie_cuda_qwen_buffers **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing original Qwen buffer handle");
    lie_cuda_qwen_buffers *b=*handle;if(!b)return LIE_OK;lie_status r=check(b,1,e);if(r!=LIE_OK)return r;
    if(b->holds)return fail(e,LIE_INVALID,"Original Qwen buffers still have consumers");
    b->closing=1;
    if(b->stream && !b->drained) { r=result(b,cudaStreamSynchronize(b->stream),e);if(r!=LIE_OK)return r;b->drained=1; }
    for(uint32_t i=LIE_QWB_COUNT;i--;)if(b->tensors[i].data) {
        const lie_cuda_qwen_buffer_tensor *s=&b->layout.tensors[i];
        r=s->pinned?result(b,cudaFreeHost(b->tensors[i].data),e):lie_cuda_memory_retire(b->memory,(lie_cache_buffer){b->tensors[i].data,s->allocation_bytes},e);
        if(r!=LIE_OK)return r;
        b->tensors[i]=(lie_cuda_span){0};
    }
    if(b->staged_event) { r=result(b,cudaEventDestroy(b->staged_event),e);if(r!=LIE_OK)return r;b->staged_event=NULL; }
    if(b->memory_pinned) { r=lie_cuda_memory_unpin(b->memory,e);if(r!=LIE_OK)return r;b->memory_pinned=0; }
    free(b);*handle=NULL;return LIE_OK;
}
static lie_status group_check(lie_cuda_qwen_buffers_group *g,uint32_t allow_failed,lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing original Qwen buffer group");
    if(!pthread_equal(g->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Qwen buffer group belongs to another thread");
    int device;cudaError_t ce=cudaGetDevice(&device);
    if(ce!=cudaSuccess) { g->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce)); }
    if(device!=g->device)return fail(e,LIE_WRONG_OWNER,"Qwen buffer group belongs to another device");
    if(!allow_failed && (g->failed || g->closing))return fail(e,LIE_BACKEND_FAILED,"Original Qwen buffer group is poisoned or closing");
    return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_group_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_group_options *o,lie_cuda_memory *m,lie_cuda_qwen_buffers_group **out,lie_error *e) {
    if(!m || !out || *out)return fail(e,LIE_INVALID,"Invalid original Qwen buffer group destination");
    lie_cuda_qwen_buffers_group_layout l;lie_status r=lie_cuda_qwen_buffers_group_plan(c,o,&l,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine original Qwen buffer group device");
    lie_cuda_qwen_buffers_group *g=calloc(1,sizeof(*g));if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original Qwen buffer group metadata");
    g->owner=pthread_self();g->device=device;g->failed=1;*out=g;
    for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role)if(l.present[role]) {
        r=lie_cuda_qwen_buffers_create(c,&l.roles[role].options,m,&g->roles[role],e);
        if(g->roles[role] && g->roles[role]->stream)g->stream=g->roles[role]->stream;
        if(r!=LIE_OK)return r;
    }
    g->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_buffers_group_hold(lie_cuda_qwen_buffers_group *g,uint32_t role,lie_cuda_qwen_buffers_view *out,lie_error *e) {
    lie_status r=group_check(g,0,e);if(r!=LIE_OK)return r;
    if(role>=LIE_QWB_GROUP_COUNT || !g->roles[role])return fail(e,LIE_INVALID,"Original Qwen buffer role is absent");
    uintptr_t p=(uintptr_t)out,at=(uintptr_t)g;
    if(!p || sizeof(*out)>UINTPTR_MAX-p || (p<at+sizeof(*g) && at<p+sizeof(*out)))return fail(e,LIE_INVALID,"Invalid or overlapping original Qwen group loan output");
    for(uint32_t other=0;other<LIE_QWB_GROUP_COUNT;++other)if(g->roles[other] &&
       !destination(g->roles[other],out,sizeof(*out),_Alignof(lie_cuda_qwen_buffers_view)))return fail(e,LIE_INVALID,"Original Qwen group loan output overlaps another role");
    return lie_cuda_qwen_buffers_hold(g->roles[role],out,e);
}
lie_status lie_cuda_qwen_buffers_group_release(lie_cuda_qwen_buffers_group *g,uint32_t role,lie_error *e) {
    lie_status r=group_check(g,1,e);if(r!=LIE_OK)return r;
    if(role>=LIE_QWB_GROUP_COUNT || !g->roles[role])return fail(e,LIE_INVALID,"Original Qwen buffer role is absent");
    return lie_cuda_qwen_buffers_release(g->roles[role],e);
}
lie_status lie_cuda_qwen_buffers_group_close(lie_cuda_qwen_buffers_group **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing original Qwen buffer group handle");
    lie_cuda_qwen_buffers_group *g=*handle;if(!g)return LIE_OK;lie_status r=group_check(g,1,e);if(r!=LIE_OK)return r;
    for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role)if(g->roles[role] && g->roles[role]->holds)return fail(e,LIE_INVALID,"Original Qwen buffer group still has consumers");
    g->closing=1;
    if(g->stream && !g->drained) { cudaError_t ce=cudaStreamSynchronize(g->stream);if(ce!=cudaSuccess) { g->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce)); }g->drained=1; }
    for(uint32_t role=LIE_QWB_GROUP_COUNT;role--;)if(g->roles[role]) {
        g->roles[role]->drained=g->drained;
        r=lie_cuda_qwen_buffers_close(&g->roles[role],e);if(r!=LIE_OK)return r;
    }
    free(g);*handle=NULL;return LIE_OK;
}
