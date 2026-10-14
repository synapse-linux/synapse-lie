/* SPDX-License-Identifier: MIT */
#include "lie/cuda_weight_allocator.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
lie_status lie_cuda_weight_allocator_plan(size_t raw,uint32_t cuts,uint64_t bytes,uint64_t *out,lie_error *e) {
    if(!out || !cuts || cuts>1048576 || raw>UINT64_MAX-511)
        return fail(e,LIE_INVALID,"Invalid shared weight allocation envelope");
    uint64_t rounded=((uint64_t)raw+511)&~UINT64_C(511),padding=(uint64_t)cuts*511;
    if(bytes>UINT64_MAX-rounded || padding>UINT64_MAX-rounded-bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Shared weight allocation request envelope overflows");
    *out=rounded+bytes+padding;return LIE_OK;
}
static lie_status plan(void *context,size_t raw,uint32_t cuts,uint64_t bytes,uint64_t *out,lie_error *e) {
    (void)context;return lie_cuda_weight_allocator_plan(raw,cuts,bytes,out,e);
}
static lie_status allocate(void *context,size_t bytes,void *queue,void **out,lie_error *e) {
    return lie_cuda_memory_allocate_stream(context,queue,bytes,out,e);
}
static lie_status retire(void *context,void **out,size_t bytes,void *queue,lie_error *e) {
    if(!out || !*out || !bytes)return fail(e,LIE_INVALID,"Invalid shared weight allocation retirement");
    lie_status s=lie_cuda_memory_retire_stream(context,queue,(lie_cache_buffer){*out,bytes},e);
    if(s==LIE_OK)*out=NULL;
    return s;
}
static lie_status record(void *context,void *data,size_t bytes,void *queue,lie_error *e) {
    return lie_cuda_memory_record_stream(context,(lie_cache_buffer){data,bytes},queue,e);
}
lie_status lie_cuda_weight_allocator(lie_cuda_memory *memory,lie_cuda_weight_ahead_allocator *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing shared weight allocator descriptor");
    lie_cache_pool_queue_status status;lie_status s=lie_cuda_memory_snapshot_queues(memory,&status,e);if(s!=LIE_OK)return s;
    if(!status.worker_borrows)return fail(e,LIE_INVALID,"Shared weight allocator requires a creator-held upload borrow");
    *out=(lie_cuda_weight_ahead_allocator){1,sizeof(*out),memory,plan,allocate,retire,record};return LIE_OK;
}
