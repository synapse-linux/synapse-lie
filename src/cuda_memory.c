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
    lie_cuda_memory *m=ctx;cudaError_t code=cudaMalloc(out,(size_t)bytes);
    if(code==cudaErrorMemoryAllocation && !*out) {
        (void)cudaGetLastError();return fail(e,LIE_RESOURCE_LIMIT,"Shared CUDA segment allocation exhausted device memory");
    }
    return result(m,code,e);
}
static lie_status release(void *ctx,lie_cache_buffer v,lie_error *e) { return result(ctx,cudaFree(v.data),e); }
static lie_status drain(void *ctx,lie_error *e) { lie_cuda_memory *m=ctx;return result(m,cudaStreamSynchronize(m->stream),e); }
lie_status lie_cuda_memory_create(const lie_cuda_memory_options *o,lie_cuda_memory **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid CUDA memory destination");
    uint64_t bytes;lie_status r=lie_cuda_memory_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine CUDA memory device");
    lie_cuda_memory *m=calloc(1,sizeof(*m));if(!m)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA memory owner");
    m->owner=pthread_self();m->device=device;m->metadata_bytes=bytes;m->failed=1;*out=m;
    cudaStream_t stream=NULL;r=result(m,cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),e);m->stream=stream;if(r!=LIE_OK)return r;
    lie_cache_pool_ops ops={1,sizeof(ops),allocate,release,drain};
    r=lie_cache_pool_create(&o->pool,&ops,m,&m->pool,e);if(r==LIE_OK)m->failed=0;return r;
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
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t bytes,void **out,lie_error *e) {
    lie_status r=check(m,0,e);if(r!=LIE_OK)return r;return lie_cache_pool_allocate(m->pool,bytes,out,e);
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer v,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;return lie_cache_pool_retire(m->pool,v,e);
}
lie_status lie_cuda_memory_empty(lie_cuda_memory *m,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;r=lie_cache_pool_empty(m->pool,e);if(r!=LIE_OK)m->failed=1;return r;
}
lie_status lie_cuda_memory_snapshot(lie_cuda_memory *m,lie_cuda_memory_status *out,lie_error *e) {
    lie_status r=check(m,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA memory snapshot");
    lie_cuda_memory_status s={.metadata_bytes=m->metadata_bytes,.pins=m->pins,.failed=m->failed};
    if(m->pool) { r=lie_cache_pool_snapshot(m->pool,&s.pool,e);if(r!=LIE_OK)return r;s.failed|=s.pool.failed; }
    *out=s;return LIE_OK;
}
lie_status lie_cuda_memory_close(lie_cuda_memory **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing shared CUDA memory handle");
    lie_cuda_memory *m=*handle;if(!m)return LIE_OK;lie_status r=check(m,1,e);if(r!=LIE_OK)return r;
    if(m->pins)return fail(e,LIE_INVALID,"Shared CUDA memory still has queue consumers");
    if(m->pool) { r=lie_cache_pool_close(&m->pool,e);if(r!=LIE_OK)return r; }
    if(m->stream) { r=result(m,cudaStreamDestroy(m->stream),e);if(r!=LIE_OK)return r;m->stream=NULL; }
    free(m);*handle=NULL;return LIE_OK;
}
