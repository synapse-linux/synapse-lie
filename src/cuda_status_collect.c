/* SPDX-License-Identifier: MIT */
#include "lie/cuda_status_collect.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t bytes,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && bytes<=s.bytes && bytes<=SIZE_MAX &&
        bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<an:x-y<bn;
}
lie_status lie_cuda_status_collect_validate(const lie_cuda_status_collect_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_STATUS_COLLECT_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->stream || !a->count ||
       a->count>a->capacity || a->capacity>4096 || !a->host_sources ||
       !a->host_result || ((uintptr_t)a->host_sources)%_Alignof(lie_cuda_status_source) ||
       ((uintptr_t)a->host_result)%4 ||
       !span(a->device_sources,(uint64_t)a->count*sizeof(lie_cuda_status_source),
           _Alignof(lie_cuda_status_source)) ||
       !span(a->device_result,4,4) ||
       overlap(a->device_sources,(uint64_t)a->count*sizeof(lie_cuda_status_source),
           a->device_result,4))
        return bad(e,"Invalid CUDA status collector workspace or queue");
    for(uint32_t i=0;i<a->count;++i) {
        const lie_cuda_status_source *s=a->host_sources+i;
        uintptr_t p=(uintptr_t)s->words;
        if(!p || p%4 || !s->count || s->count>1048576 ||
           (uint64_t)s->count*4>UINTPTR_MAX-p ||
           overlap((lie_cuda_span){(void*)s->words,(uint64_t)s->count*4},
               (uint64_t)s->count*4,a->device_result,4) ||
           overlap((lie_cuda_span){(void*)s->words,(uint64_t)s->count*4},
               (uint64_t)s->count*4,a->device_sources,
               (uint64_t)a->count*sizeof(lie_cuda_status_source)))
            return bad(e,"Invalid CUDA status source or alias");
    }
    return LIE_OK;
}
