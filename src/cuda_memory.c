/* SPDX-License-Identifier: MIT */
/* Shared numerical resource ownership only; no CPU model forward. */
#include "cuda_memory_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int setup_span(const void *p,size_t n,size_t alignment) {
    uintptr_t v=(uintptr_t)p;return v && !(v%alignment) && n<=UINTPTR_MAX-v;
}
static int setup_overlap(const void *a,size_t na,const void *b,size_t nb) {
    if(!a || !b)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<na:x-y<nb;
}
static lie_status result(lie_cuda_memory *m,cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    m->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static lie_status check(lie_cuda_memory *m,uint32_t failed,lie_error *e) {
    if(!m)return fail(e,LIE_INVALID,"Missing shared CUDA memory owner");
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA memory belongs to another thread");
    int device;lie_status r=result(m,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=m->device)return fail(e,LIE_WRONG_OWNER,"CUDA memory belongs to another device");
    if(m->failed && !failed)return fail(e,LIE_BACKEND_FAILED,"Shared CUDA memory owner is poisoned");
    return LIE_OK;
}
static lie_status allocate(void *ctx,uint64_t bytes,void **out,lie_error *e) {
    lie_cuda_memory *m=ctx;cudaError_t code;
    if(m->capture_active) {
        enum cudaStreamCaptureMode mode=cudaStreamCaptureModeRelaxed;
        code=cudaThreadExchangeStreamCaptureMode(&mode);if(code!=cudaSuccess)return result(m,code,e);
        code=cudaMalloc(out,(size_t)bytes);
        cudaError_t restored=cudaThreadExchangeStreamCaptureMode(&mode);
        if(restored!=cudaSuccess)return result(m,restored,e);
    } else code=cudaMalloc(out,(size_t)bytes);
    if(code==cudaErrorMemoryAllocation && !*out) {
        (void)cudaGetLastError();return fail(e,LIE_RESOURCE_LIMIT,"Shared CUDA segment allocation exhausted device memory");
    }
    return result(m,code,e);
}
static lie_status release(void *ctx,lie_cache_buffer v,lie_error *e) { return result(ctx,cudaFree(v.data),e); }
static lie_status drain(void *ctx,lie_error *e) {
    lie_cuda_memory *m=ctx;lie_status s=result(m,cudaStreamSynchronize(m->stream),e);if(s!=LIE_OK)return s;
    if(m->upload) {s=result(m,cudaStreamSynchronize(m->upload),e);if(s!=LIE_OK)return s;}
    return m->capture?result(m,cudaStreamSynchronize(m->capture),e):LIE_OK;
}
static lie_cuda_memory_event *event_token(lie_cuda_memory *m,void *event) {
    uintptr_t base=(uintptr_t)m->events,p=(uintptr_t)event;
    uint64_t extent=((uint64_t)m->max_events+1)*sizeof(*m->events);
    if(!base || p<base+sizeof(*m->events) || p-base>=extent || (p-base)%sizeof(*m->events))return NULL;
    lie_cuda_memory_event *token=event;return token->borrowed?token:NULL;
}
/* Native event callbacks are serialized by the shared core pool lock, including
 * calls from preparatory workers. Completed events return to this reusable
 * per-device pool; raw CUDA event destruction belongs to checked final close. */
static lie_status record_event(void *context,uintptr_t queue,void **out,lie_error *e) {
    lie_cuda_memory *m=context;
    if(!out || (queue!=(uintptr_t)m->stream && queue!=(uintptr_t)m->upload && queue!=(uintptr_t)m->capture))
        return fail(e,LIE_INVALID,"Unknown shared CUDA cache event queue");
    lie_cuda_memory_event *token=*out;
    if(token && !event_token(m,token))return fail(e,LIE_INVALID,"Unknown shared CUDA cache event loan");
    if(!token) {
        if(!m->free_event)return fail(e,LIE_RESOURCE_LIMIT,"Shared CUDA cache event tokens exhausted");
        token=m->events+m->free_event;m->free_event=token->next;token->next=0;token->borrowed=1;token->recorded=0;*out=token;
    }
    lie_status s=LIE_OK;
    if(!token->event) {
        cudaEvent_t event=NULL;s=result(m,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);token->event=event;
    }
    if(s==LIE_OK) {s=result(m,cudaEventRecord(token->event,(cudaStream_t)queue),e);if(s==LIE_OK)token->recorded=1;}
    return s;
}
static lie_status poll_event(void *context,void *opaque,uint32_t *ready,lie_error *e) {
    lie_cuda_memory *m=context;lie_cuda_memory_event *token=event_token(m,opaque);
    if(!token || !token->recorded || !ready)return fail(e,LIE_INVALID,"Invalid shared CUDA cache event poll");
    *ready=0;cudaError_t code=cudaEventQuery(token->event);
    if(code==cudaErrorNotReady) {(void)cudaGetLastError();return LIE_OK;}
    lie_status s=result(m,code,e);if(s==LIE_OK)*ready=1;return s;
}
static lie_status wait_event(void *context,void *opaque,lie_error *e) {
    lie_cuda_memory *m=context;lie_cuda_memory_event *token=event_token(m,opaque);
    if(!token || !token->recorded)return fail(e,LIE_INVALID,"Invalid shared CUDA cache event wait");
    return result(m,cudaEventSynchronize(token->event),e);
}
static lie_status return_event(void *context,void **out,lie_error *e) {
    lie_cuda_memory *m=context;
    if(!out || !event_token(m,*out))return fail(e,LIE_INVALID,"Invalid shared CUDA cache event return");
    lie_cuda_memory_event *token=*out;token->recorded=0;token->borrowed=0;token->next=m->free_event;
    m->free_event=(uint32_t)(token-m->events);*out=NULL;return LIE_OK;
}
static lie_status create(const lie_cuda_memory_options *o,uint32_t events,lie_cuda_memory **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid CUDA memory destination");
    uint64_t bytes;lie_status r=events?lie_cuda_memory_plan_queued(o,events,&bytes,e):lie_cuda_memory_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine CUDA memory device");
    lie_cuda_memory *m=calloc(1,sizeof(*m));if(!m)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA memory owner");
    m->owner=pthread_self();m->device=device;m->metadata_bytes=bytes;
    atomic_init(&m->failed,1);atomic_init(&m->upload_pins,0);*out=m;
    lie_kernel_setup_options setup={1,sizeof(setup),LIE_CUDA_MEMORY_KERNEL_ENTRIES,0,o->metadata_budget_bytes};
    r=lie_kernel_setup_create(&setup,&m->kernel_setup,e);if(r!=LIE_OK)return r;
    if(events) {
        m->max_events=events;m->events=calloc((size_t)events+1,sizeof(*m->events));
        if(!m->events)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate shared CUDA cache event tokens");
        m->free_event=1;for(uint32_t i=1;i<=events;++i)m->events[i].next=i<events?i+1:0;
    }
    cudaStream_t stream=NULL;r=result(m,cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),e);m->stream=stream;if(r!=LIE_OK)return r;
    lie_cache_pool_ops ops={1,sizeof(ops),allocate,release,drain};
    if(events) {
        lie_cache_pool_events callbacks={1,sizeof(callbacks),record_event,poll_event,wait_event,return_event};
        r=lie_cache_pool_create_queued(&o->pool,&ops,m,&callbacks,(uintptr_t)m->stream,3,events,&m->pool,e);
    } else r=lie_cache_pool_create(&o->pool,&ops,m,&m->pool,e);
    if(r==LIE_OK)m->failed=0;
    return r;
}
lie_status lie_cuda_memory_create(const lie_cuda_memory_options *o,lie_cuda_memory **out,lie_error *e) {return create(o,0,out,e);}
lie_status lie_cuda_memory_create_queued(const lie_cuda_memory_options *o,uint32_t events,lie_cuda_memory **out,lie_error *e) {
    if(!events)return fail(e,LIE_INVALID,"Queued CUDA memory requires an event envelope");
    return create(o,events,out,e);
}
lie_status lie_cuda_memory_pin_upload(lie_cuda_memory *m,void **out,lie_error *e) {
    lie_status s=check(m,0,e);if(s!=LIE_OK)return s;
    if(!out || !m->events || !m->pool)return fail(e,LIE_UNSUPPORTED,"CUDA memory has no queued upload profile");
    if(atomic_load(&m->upload_pins)==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA upload borrows exhausted");
    if(!m->upload) {
        cudaStream_t stream=NULL;s=result(m,cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),e);m->upload=stream;if(s!=LIE_OK)return s;
    }
    s=lie_cache_pool_pin_workers(m->pool,e);if(s!=LIE_OK)return s;
    atomic_fetch_add(&m->upload_pins,1);*out=m->upload;return LIE_OK;
}
lie_status lie_cuda_memory_unpin_upload(lie_cuda_memory *m,lie_error *e) {
    lie_status s=check(m,1,e);if(s!=LIE_OK)return s;
    if(!atomic_load(&m->upload_pins))return fail(e,LIE_INVALID,"CUDA memory has no upload borrow");
    s=lie_cache_pool_unpin_workers(m->pool,e);if(s!=LIE_OK)return s;atomic_fetch_sub(&m->upload_pins,1);return LIE_OK;
}
static lie_status stream_check(lie_cuda_memory *m,void *stream,uint32_t failed,lie_error *e) {
    if(!m || !m->events)return fail(e,LIE_UNSUPPORTED,"CUDA memory has no queued allocation profile");
    uint32_t creator=pthread_equal(m->owner,pthread_self());
    if(!creator && (!atomic_load(&m->upload_pins) || stream!=m->upload))
        return fail(e,LIE_WRONG_OWNER,"Foreign CUDA allocation requires its borrowed upload queue");
    if(stream!=m->stream && stream!=m->upload && stream!=m->capture)return fail(e,LIE_WRONG_OWNER,"Unknown shared CUDA allocation queue");
    int device;lie_status s=result(m,cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=m->device)return fail(e,LIE_WRONG_OWNER,"CUDA queue allocation belongs to another device");
    if(m->failed && !failed)return fail(e,LIE_BACKEND_FAILED,"Shared CUDA memory owner is poisoned");
    return LIE_OK;
}
lie_status lie_cuda_memory_allocate_stream(lie_cuda_memory *m,void *stream,uint64_t bytes,void **out,lie_error *e) {
    lie_status s=stream_check(m,stream,0,e);if(s!=LIE_OK)return s;
    return lie_cache_pool_allocate_queue(m->pool,(uintptr_t)stream,bytes,out,e);
}
lie_status lie_cuda_memory_retire_stream(lie_cuda_memory *m,void *stream,lie_cache_buffer buffer,lie_error *e) {
    lie_status s=stream_check(m,stream,1,e);if(s!=LIE_OK)return s;
    return lie_cache_pool_retire_queue(m->pool,(uintptr_t)stream,buffer,e);
}
lie_status lie_cuda_memory_record_stream(lie_cuda_memory *m,lie_cache_buffer buffer,void *stream,lie_error *e) {
    lie_status s=check(m,0,e);if(s!=LIE_OK)return s;s=stream_check(m,stream,0,e);if(s!=LIE_OK)return s;
    return lie_cache_pool_record_stream(m->pool,buffer,(uintptr_t)stream,e);
}
lie_status lie_cuda_memory_snapshot_queues(lie_cuda_memory *m,lie_cache_pool_queue_status *out,lie_error *e) {
    lie_status s=check(m,1,e);if(s!=LIE_OK)return s;return lie_cache_pool_snapshot_queues(m->pool,out,e);
}
lie_status lie_cuda_memory_pin(lie_cuda_memory *m,void **out,lie_error *e) {
    lie_status r=check(m,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing shared CUDA queue output");
    if(m->pins==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA memory pin counter exhausted");
    ++m->pins;*out=m->stream;return LIE_OK;
}
lie_status lie_cuda_memory_unpin(lie_cuda_memory *m,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;
    if(!m->pins)return fail(e,LIE_INVALID,"CUDA memory has no queue pin");
    --m->pins;return LIE_OK;
}
lie_status lie_cuda_memory_kernel_setup(lie_cuda_memory *m,lie_kernel_setup **out,lie_error *e) {
    if(e && (!setup_span(e,sizeof(*e),_Alignof(lie_error)) || setup_overlap(e,sizeof(*e),m,sizeof(*m)) ||
        setup_overlap(e,sizeof(*e),out,sizeof(*out))))return LIE_INVALID;
    if(!setup_span(out,sizeof(*out),_Alignof(lie_kernel_setup *)) || setup_overlap(out,sizeof(*out),m,sizeof(*m)))
        return fail(e,LIE_INVALID,"Invalid CUDA memory kernel setup destination");
    if(!m || !m->pins || !m->kernel_setup)return fail(e,LIE_INVALID,"Kernel setup borrow requires a pinned CUDA memory parent");
    /* Validate child metadata aliases before an SDK error can write through e.
     * The temporary loan is withdrawn if the parent/device check fails. */
    lie_status r=lie_kernel_setup_borrow(m->kernel_setup,out,e);if(r!=LIE_OK)return r;
    r=check(m,0,e);if(r!=LIE_OK)*out=NULL;return r;
}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t bytes,void **out,lie_error *e) {
    lie_status r=check(m,0,e);if(r!=LIE_OK)return r;
    return m->capture_active?lie_cache_pool_allocate_queue(m->pool,(uintptr_t)m->capture,bytes,out,e):
        lie_cache_pool_allocate(m->pool,bytes,out,e);
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer v,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;return lie_cache_pool_retire_origin(m->pool,v,e);
}
lie_status lie_cuda_memory_empty(lie_cuda_memory *m,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;r=lie_cache_pool_empty(m->pool,e);if(r!=LIE_OK)m->failed=1;return r;
}
lie_status lie_cuda_memory_snapshot(lie_cuda_memory *m,lie_cuda_memory_status *out,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA memory snapshot");
    lie_cuda_memory_status s={.metadata_bytes=m->metadata_bytes,.pins=m->pins,.failed=m->failed};
    if(m->pool) { r=lie_cache_pool_snapshot(m->pool,&s.pool,e);if(r!=LIE_OK)return r;s.failed|=s.pool.failed; }
    if(m->kernel_setup) {r=lie_kernel_setup_snapshot(m->kernel_setup,&s.kernel_setup,e);if(r!=LIE_OK)return r;s.failed|=s.kernel_setup.failed;}
    *out=s;return LIE_OK;
}
lie_status lie_cuda_memory_close(lie_cuda_memory **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing shared CUDA memory handle");
    lie_cuda_memory *m=*handle;if(!m)return LIE_OK;lie_status r=check(m,1,e);if(r!=LIE_OK)return r;
    if(m->pins || atomic_load(&m->upload_pins) || m->graph_contexts || m->capture_active)
        return fail(e,LIE_INVALID,"Shared CUDA memory still has queue or graph consumers");
    if(m->pool) { r=lie_cache_pool_close(&m->pool,e);if(r!=LIE_OK)return r; }
    if(m->kernel_setup) {r=lie_kernel_setup_close(&m->kernel_setup,e);if(r!=LIE_OK)return r;}
    if(m->events)for(uint32_t i=1;i<=m->max_events;++i) {
        if(m->events[i].borrowed)return fail(e,LIE_INVALID,"Shared CUDA memory still has borrowed cache events");
        if(m->events[i].event) {r=result(m,cudaEventDestroy(m->events[i].event),e);if(r!=LIE_OK)return r;m->events[i].event=NULL;}
    }
    if(m->capture) {r=result(m,cudaStreamDestroy(m->capture),e);if(r!=LIE_OK)return r;m->capture=NULL;}
    if(m->upload) {r=result(m,cudaStreamDestroy(m->upload),e);if(r!=LIE_OK)return r;m->upload=NULL;}
    if(m->stream) { r=result(m,cudaStreamDestroy(m->stream),e);if(r!=LIE_OK)return r;m->stream=NULL; }
    free(m->events);free(m);*handle=NULL;return LIE_OK;
}
