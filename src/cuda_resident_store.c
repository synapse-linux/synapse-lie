/* SPDX-License-Identifier: MIT */
/* Shared C17 persistent CUDA array lifetime for native model owners. */
#include "lie/cuda_resident_store.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_resident_store {
    pthread_t owner;
    int device;
    lie_cuda_memory *memory;
    cudaStream_t stream;
    lie_cuda_span *array;
    uint32_t count,capacity,pinned,failed;
    uint64_t bytes,budget;
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status cuda_status(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA resident store failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status check(lie_cuda_resident_store *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing CUDA resident store");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"CUDA resident store belongs to another thread");
    int device;lie_status s=cuda_status(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=r->device)return fail(e,LIE_WRONG_OWNER,"CUDA resident store belongs to another device");
    if(r->failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"CUDA resident store is poisoned");
    return LIE_OK;
}
lie_status lie_cuda_resident_store_create(lie_cuda_memory *memory,uint32_t capacity,
    uint64_t budget,lie_cuda_resident_store **out,lie_error *e) {
    if(!memory || !out || *out || !capacity || !budget)
        return fail(e,LIE_INVALID,"Invalid CUDA resident store parent or envelope");
    lie_cuda_resident_store *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA resident store");
    r->owner=pthread_self();r->memory=memory;r->capacity=capacity;r->budget=budget;
    r->array=calloc(capacity,sizeof(*r->array));
    *out=r;
    if(!r->array)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate resident array registry");
    lie_status s=cuda_status(cudaGetDevice(&r->device),e);if(s!=LIE_OK)return s;
    s=lie_cuda_memory_pin(memory,(void**)&r->stream,e);if(s!=LIE_OK)return s;
    r->pinned=1;return LIE_OK;
}
static lie_status slot(lie_cuda_resident_store *r,uint64_t bytes,lie_cuda_span **out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!bytes || bytes>SIZE_MAX || r->count>=r->capacity ||
       bytes>r->budget-r->bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA resident array exceeds admitted envelope");
    *out=r->array+r->count;return LIE_OK;
}
lie_status lie_cuda_resident_allocate(void *context,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    lie_cuda_resident_store *r=context;lie_cuda_span *entry;
    if(!out || out->data || out->bytes)
        return fail(e,LIE_INVALID,"Resident output is not empty");
    lie_status s=slot(r,bytes,&entry,e);if(s!=LIE_OK)return s;
    entry->bytes=bytes;++r->count;
    s=lie_cuda_memory_allocate(r->memory,bytes,&entry->data,e);
    if(entry->data)r->bytes+=bytes;
    if(s!=LIE_OK) {r->failed=1;return s;}
    *out=*entry;return LIE_OK;
}
lie_status lie_cuda_resident_take(void *context,lie_cuda_weight_tensor **loan,
    lie_cuda_span *out,lie_error *e) {
    lie_cuda_resident_store *r=context;lie_cuda_span *entry;
    if(!loan || !*loan || !out || out->data || out->bytes)
        return fail(e,LIE_INVALID,"Invalid resident original-weight transfer");
    lie_cuda_span source=lie_cuda_weight_tensor_span(*loan);
    lie_status s=slot(r,source.bytes,&entry,e);if(s!=LIE_OK)return s;
    ++r->count;
    s=lie_cuda_weight_tensor_detach(loan,entry,e);
    if(entry->data)r->bytes+=entry->bytes;
    if(s!=LIE_OK) {r->failed=1;return s;}
    *out=*entry;return LIE_OK;
}
lie_status lie_cuda_resident_adopt(void *context,lie_cuda_span *source,lie_error *e) {
    lie_cuda_resident_store *r=context;lie_cuda_span *entry;
    if(!source || !source->data || !source->bytes)
        return fail(e,LIE_INVALID,"Missing resident temporary transfer");
    lie_status s=slot(r,source->bytes,&entry,e);if(s!=LIE_OK)return s;
    *entry=*source;r->bytes+=entry->bytes;++r->count;
    *source=(lie_cuda_span){0};return LIE_OK;
}
lie_status lie_cuda_resident_store_snapshot(lie_cuda_resident_store *r,
    lie_cuda_resident_store_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA resident store snapshot");
    uint32_t live=0;
    for(uint32_t i=0;i<r->count;++i)if(r->array[i].data)++live;
    *out=(lie_cuda_resident_store_state){r->count,live,r->capacity,r->failed,r->bytes,r->budget};
    return LIE_OK;
}
void *lie_cuda_resident_store_stream(const lie_cuda_resident_store *r) {
    return r && r->pinned && pthread_equal(r->owner,pthread_self())?r->stream:NULL;
}
lie_status lie_cuda_resident_store_close(lie_cuda_resident_store **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA resident close handle");
    lie_cuda_resident_store *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->pinned) {s=cuda_status(cudaStreamSynchronize(r->stream),e);if(s!=LIE_OK)return s;}
    for(uint32_t i=0;i<r->count;++i)if(r->array[i].data) {
        lie_cuda_span span=r->array[i];
        s=lie_cuda_memory_retire(r->memory,(lie_cache_buffer){span.data,span.bytes},e);
        if(s!=LIE_OK)return s;
        r->array[i]=(lie_cuda_span){0};r->bytes-=span.bytes;
    }
    if(r->pinned) {
        s=cuda_status(cudaStreamSynchronize(r->stream),e);if(s!=LIE_OK)return s;
        s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;
    }
    free(r->array);free(r);*out=NULL;return LIE_OK;
}
