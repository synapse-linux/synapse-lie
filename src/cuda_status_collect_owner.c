/* SPDX-License-Identifier: MIT */
/* Shared C17 pinned/device lifetime for an inference status reduction. */
#include "lie/cuda_status_collect.h"
#include "lie/cuda_resident_store.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_status_collector {
    pthread_t owner;
    lie_cuda_resident_store *store;
    lie_cuda_span device_sources,device_result;
    void *pinned;
    uint32_t capacity;
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status cuda_status(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),
        "CUDA status owner failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_status_collector_plan(uint32_t capacity,uint64_t *device_bytes,
    uint64_t *pinned_bytes,lie_error *e) {
    if(!capacity || capacity>4096 || !device_bytes || !pinned_bytes ||
       device_bytes==pinned_bytes)
        return fail(e,LIE_INVALID,"Invalid CUDA status owner plan");
    uint64_t descriptors=(uint64_t)capacity*sizeof(lie_cuda_status_source);
    *device_bytes=descriptors+4;
    *pinned_bytes=descriptors+4;
    return LIE_OK;
}
lie_status lie_cuda_status_collector_create(lie_cuda_memory *memory,uint32_t capacity,
    uint64_t budget,lie_cuda_status_collector **out,lie_error *e) {
    uint64_t device,pinned;
    lie_status s=lie_cuda_status_collector_plan(capacity,&device,&pinned,e);
    if(s!=LIE_OK)return s;
    if(!memory || !out || *out || budget<device)
        return fail(e,LIE_INVALID,"Invalid CUDA status owner parent or budget");
    lie_cuda_status_collector *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA status owner");
    *out=r;r->owner=pthread_self();r->capacity=capacity;
    s=lie_cuda_resident_store_create(memory,2,budget,&r->store,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_resident_allocate(r->store,device-4,&r->device_sources,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_resident_allocate(r->store,4,&r->device_result,e);
    if(s!=LIE_OK)return s;
    s=cuda_status(cudaMallocHost(&r->pinned,(size_t)pinned),e);
    return s;
}
lie_status lie_cuda_status_collector_borrow(lie_cuda_status_collector *r,
    lie_cuda_status_collect_args *out,lie_error *e) {
    if(!r || !out || !r->store || !r->pinned || !r->device_sources.data ||
       !r->device_result.data)
        return fail(e,LIE_INVALID,"Incomplete CUDA status owner or borrow destination");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"CUDA status owner belongs to another thread");
    lie_cuda_resident_store_state state;
    lie_status s=lie_cuda_resident_store_snapshot(r->store,&state,e);
    if(s!=LIE_OK)return s;
    if(state.failed || state.live_arrays!=2)
        return fail(e,LIE_BACKEND_FAILED,"CUDA status owner is incomplete or poisoned");
    uint64_t descriptor_bytes=(uint64_t)r->capacity*sizeof(lie_cuda_status_source);
    *out=(lie_cuda_status_collect_args){.abi_version=LIE_CUDA_STATUS_COLLECT_ABI,
        .struct_bytes=sizeof(*out),.capacity=r->capacity,
        .stream=lie_cuda_resident_store_stream(r->store),
        .host_sources=(lie_cuda_status_source*)r->pinned,
        .device_sources=r->device_sources,.device_result=r->device_result,
        .host_result=(uint32_t*)((char*)r->pinned+descriptor_bytes)};
    return LIE_OK;
}
lie_status lie_cuda_status_collector_close(lie_cuda_status_collector **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA status owner close destination");
    lie_cuda_status_collector *r=*out;if(!r)return LIE_OK;
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"CUDA status owner belongs to another thread");
    lie_status s=lie_cuda_resident_store_close(&r->store,e);
    if(s!=LIE_OK)return s;
    if(r->pinned) {
        s=cuda_status(cudaFreeHost(r->pinned),e);if(s!=LIE_OK)return s;
        r->pinned=NULL;
    }
    free(r);*out=NULL;return LIE_OK;
}
