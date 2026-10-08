/* SPDX-License-Identifier: MIT */
#include "cuda_memory_internal.h"
#include <stdio.h>
static lie_status setup_bytes(const lie_cuda_memory_options *o,uint64_t *out,lie_error *e) {
    lie_kernel_setup_options s={1,sizeof(s),LIE_CUDA_MEMORY_KERNEL_ENTRIES,0,o->metadata_budget_bytes};
    return lie_kernel_setup_plan(&s,out,e);
}
lie_status lie_cuda_memory_plan(const lie_cuda_memory_options *o,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_CUDA_MEMORY_ABI || o->struct_bytes!=sizeof(*o)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid shared CUDA memory options");
        return LIE_INVALID;
    }
    uint64_t pool;lie_status r=lie_cache_pool_metadata(&o->pool,&pool,e);if(r!=LIE_OK)return r;
    uint64_t setup; r=setup_bytes(o,&setup,e);if(r!=LIE_OK)return r;
    if(pool>UINT64_MAX-sizeof(lie_cuda_memory)-setup) {
        if(e)snprintf(e->message,sizeof(e->message),"Shared CUDA memory metadata size overflows");
        return LIE_RESOURCE_LIMIT;
    }
    uint64_t bytes=sizeof(lie_cuda_memory)+pool+setup;
    if(bytes>o->metadata_budget_bytes || bytes>SIZE_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"Shared CUDA memory metadata exceeds budget");
        return LIE_RESOURCE_LIMIT;
    }
    *out=bytes;return LIE_OK;
}
lie_status lie_cuda_memory_plan_queued(const lie_cuda_memory_options *o,uint32_t events,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_CUDA_MEMORY_ABI || o->struct_bytes!=sizeof(*o)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid shared queued CUDA memory options");
        return LIE_INVALID;
    }
    uint64_t pool;lie_status r=lie_cache_pool_metadata_queued(&o->pool,3,events,&pool,e);if(r!=LIE_OK)return r;
    uint64_t setup;r=setup_bytes(o,&setup,e);if(r!=LIE_OK)return r;
    uint64_t fixed=sizeof(lie_cuda_memory)+setup+((uint64_t)events+1)*sizeof(lie_cuda_memory_event);
    if(pool>UINT64_MAX-fixed) {
        if(e)snprintf(e->message,sizeof(e->message),"Shared queued CUDA memory metadata size overflows");
        return LIE_RESOURCE_LIMIT;
    }
    uint64_t bytes=pool+fixed;
    if(bytes>o->metadata_budget_bytes || bytes>SIZE_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"Shared queued CUDA memory metadata exceeds budget");
        return LIE_RESOURCE_LIMIT;
    }
    *out=bytes;return LIE_OK;
}
