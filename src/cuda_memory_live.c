/* SPDX-License-Identifier: MIT */
#include "lie/cuda_memory_live.h"
#include "cuda_memory_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *text) { if(e)snprintf(e->message,sizeof(e->message),"%s",text);return r; }
static lie_status observe(const lie_memory_live_options *o,lie_memory_live_observation *v,lie_error *e) {
    *v=(lie_memory_live_observation){0};size_t free_bytes,total;
    cudaError_t code=cudaMemGetInfo(&free_bytes,&total);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    v->device_free_bytes=free_bytes;v->device_total_bytes=total;
    lie_memory_live_result initial;lie_status r=lie_memory_live_calculate(o,v,&initial,e);if(r!=LIE_OK)return r;
    r=lie_memory_live_read_host(&v->host_total_bytes,&v->host_available_bytes,&v->host_known,e);if(r!=LIE_OK)return r;
    if(v->host_known) { int integrated=0;code=cudaDeviceGetAttribute(&integrated,cudaDevAttrIntegrated,0);v->integrated=code==cudaSuccess && integrated!=0; }
    return LIE_OK;
}
lie_status lie_cuda_memory_available(const lie_memory_live_options *o,lie_memory_live_result *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA available memory result");
    lie_memory_live_observation v;lie_status r=observe(o,&v,e);return r==LIE_OK?lie_memory_live_calculate(o,&v,out,e):r;
}
lie_status lie_cuda_memory_available_observation(const lie_memory_live_options *o,lie_memory_live_observation *raw,lie_memory_live_result *out,lie_error *e) {
    if(!raw || !out)return fail(e,LIE_INVALID,"Missing original capacity memory observation outputs");
    uintptr_t a=(uintptr_t)raw,b=(uintptr_t)out;
    if(a<=b?b-a<sizeof(*raw):a-b<sizeof(*out))return fail(e,LIE_INVALID,"Capacity memory observation outputs overlap");
    lie_memory_live_observation v;lie_memory_live_result r;lie_status s=observe(o,&v,e);if(s!=LIE_OK)return s;
    s=lie_memory_live_calculate(o,&v,&r,e);if(s==LIE_OK) {*raw=v;*out=r;}return s;
}
lie_status lie_cuda_memory_live_snapshot(lie_cuda_memory *m,const lie_memory_live_options *o,lie_memory_live_result *out,lie_error *e) {
    if(!m || !out)return fail(e,LIE_INVALID,"Missing shared CUDA live memory owner or result");
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA live memory belongs to another thread");
    int device;cudaError_t code=cudaGetDevice(&device);if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(device!=m->device)return fail(e,LIE_WRONG_OWNER,"CUDA live memory belongs to another device");
    if(m->failed || !m->pool)return fail(e,LIE_BACKEND_FAILED,"Shared CUDA memory is not available for live observation");
    lie_memory_live_observation v;lie_status r=observe(o,&v,e);if(r!=LIE_OK)return r;
    lie_cache_pool_status s;r=lie_cache_pool_snapshot(m->pool,&s,e);if(r!=LIE_OK)return r;
    if(s.failed)return fail(e,LIE_BACKEND_FAILED,"Shared CUDA memory pool is poisoned");
    v.reserved_bytes=s.reserved_bytes;v.allocated_bytes=s.allocated_bytes;return lie_memory_live_calculate(o,&v,out,e);
}
