/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 CUDA Reader two-event upload path; C17 resource owner
 * shared by models, separate from model loading and HTTP. */
#include "lie/cuda_direct_reader.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_direct_reader {
    pthread_t owner;
    int device;
    lie_cuda_memory *memory;
    lie_direct_reader *reader;
    cudaStream_t stream;
    cudaEvent_t event[2];
    uint32_t recorded[2],pinned;
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status cuda_status(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA direct Reader failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status allocate(void *context,size_t bytes,uint32_t pinned,void **out,lie_error *e) {
    (void)context;
    if(pinned)return cuda_status(cudaMallocHost(out,bytes),e);
    *out=malloc(bytes);
    return *out?LIE_OK:fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate buffered Reader source");
}
static lie_status release(void *context,void *ptr,uint32_t pinned,lie_error *e) {
    (void)context;
    if(pinned)return cuda_status(cudaFreeHost(ptr),e);
    free(ptr);return LIE_OK;
}
static lie_status copy(void *context,void *device,const void *host,size_t bytes,
    uint32_t blocking,uint32_t slot,lie_error *e) {
    lie_cuda_direct_reader *r=context;
    if(!blocking) {
        if(slot>=2)return fail(e,LIE_INVALID,"Invalid CUDA Reader upload slot");
        r->recorded[slot]=0;
    }
    lie_status s=cuda_status(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,r->stream),e);
    if(s!=LIE_OK)return s;
    return blocking?cuda_status(cudaStreamSynchronize(r->stream),e):LIE_OK;
}
static lie_status record(void *context,uint32_t slot,lie_error *e) {
    lie_cuda_direct_reader *r=context;
    if(slot>=2)return fail(e,LIE_INVALID,"Invalid CUDA Reader event slot");
    lie_status s;
    if(r->event[slot]) {
        s=cuda_status(cudaEventDestroy(r->event[slot]),e);if(s!=LIE_OK)return s;
        r->event[slot]=NULL;
    }
    s=cuda_status(cudaEventCreateWithFlags(&r->event[slot],cudaEventDisableTiming),e);
    if(s!=LIE_OK)return s;
    s=cuda_status(cudaEventRecord(r->event[slot],r->stream),e);
    if(s==LIE_OK)r->recorded[slot]=1;
    return s;
}
static lie_status wait_slot(void *context,uint32_t slot,lie_error *e) {
    lie_cuda_direct_reader *r=context;
    if(slot>=2)return fail(e,LIE_INVALID,"Invalid CUDA Reader wait slot");
    return cuda_status(r->recorded[slot] && r->event[slot]?
        cudaEventSynchronize(r->event[slot]):cudaStreamSynchronize(r->stream),e);
}
static lie_status drain(void *context,lie_error *e) {
    return cuda_status(cudaStreamSynchronize(((lie_cuda_direct_reader*)context)->stream),e);
}
lie_status lie_cuda_direct_reader_create(lie_cuda_memory *memory,uint64_t budget,
    lie_cuda_direct_reader **out,lie_error *e) {
    if(!memory || !out || *out || !budget)
        return fail(e,LIE_INVALID,"Invalid CUDA direct Reader parent or budget");
    lie_cuda_direct_reader *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA Reader owner");
    r->owner=pthread_self();r->memory=memory;*out=r;
    lie_status s=cuda_status(cudaGetDevice(&r->device),e);if(s!=LIE_OK)return s;
    s=lie_cuda_memory_pin(memory,(void**)&r->stream,e);if(s!=LIE_OK)return s;
    r->pinned=1;
    lie_direct_reader_backend backend={1,sizeof(backend),r,allocate,release,copy,record,wait_slot,drain};
    return lie_direct_reader_create(&backend,budget,&r->reader,e);
}
lie_direct_reader *lie_cuda_direct_reader_reader(lie_cuda_direct_reader *r) {
    return r?r->reader:NULL;
}
lie_status lie_cuda_direct_reader_synchronize(lie_cuda_direct_reader *r,
    lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing CUDA direct Reader owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"CUDA direct Reader belongs to another thread");
    int device;lie_status s=cuda_status(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"CUDA direct Reader belongs to another device");
    lie_direct_reader_state state;
    s=lie_direct_reader_snapshot(r->reader,&state,e);if(s!=LIE_OK)return s;
    if(state.active_host_reads)
        return fail(e,LIE_INVALID,"CUDA direct Reader still has an active source callback");
    return cuda_status(cudaStreamSynchronize(r->stream),e);
}
lie_status lie_cuda_direct_reader_close(lie_cuda_direct_reader **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA Reader close handle");
    lie_cuda_direct_reader *r=*out;if(!r)return LIE_OK;
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"CUDA Reader belongs to another thread");
    int device;lie_status s=cuda_status(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=r->device)return fail(e,LIE_WRONG_OWNER,"CUDA Reader belongs to another device");
    s=lie_direct_reader_close(&r->reader,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<2;++i)if(r->event[i]) {
        s=cuda_status(cudaEventDestroy(r->event[i]),e);if(s!=LIE_OK)return s;
        r->event[i]=NULL;r->recorded[i]=0;
    }
    if(r->pinned) {s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;}
    free(r);*out=NULL;return LIE_OK;
}
