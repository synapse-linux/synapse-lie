/* SPDX-License-Identifier: MIT */
/* Queue the packed Antirez AttnStep cohort tables on the forward stream. */
#include "lie/cuda_qwen4exp_state.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(const void *p,uint64_t bytes,uint64_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at&&!(at%alignment)&&bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,uint64_t an,const void *b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static int pointer_type(const void *p,enum cudaMemoryType expected) {
    struct cudaPointerAttributes attributes;
    cudaError_t s=cudaPointerGetAttributes(&attributes,p);
    if(s!=cudaSuccess)return 0;
#if CUDART_VERSION >= 10000
    return attributes.type==expected;
#else
    return attributes.memoryType==expected;
#endif
}
static lie_status cuda_fail(lie_error *e,cudaError_t code) {
    if(e)snprintf(e->message,sizeof(e->message),"Qwen4Exp QSA table upload failed: %s",
        cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}

lie_status lie_cuda_qwen4exp_qsa_cohort_upload(
    lie_row_tables_span host_ints,lie_row_tables_span host_pointers,
    lie_row_tables_span host_capacities,lie_cuda_span device_ints,
    lie_cuda_span device_pointers,lie_cuda_span device_capacities,
    const lie_row_tables_info *layout,void *stream,lie_error *e) {
    if(!layout||!stream||!layout->streams||!layout->layers||
       !layout->pointer_fields||!layout->i32_bytes||!layout->i64_bytes)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA table upload layout");
    const uint64_t capacity_bytes=(uint64_t)layout->streams*sizeof(uint32_t);
    if(!span(host_ints.data,layout->i32_bytes,4u)||
       !span(host_pointers.data,layout->i64_bytes,8u)||
       !span(host_capacities.data,capacity_bytes,4u)||
       !span(device_ints.data,layout->i32_bytes,4u)||
       !span(device_pointers.data,layout->i64_bytes,8u)||
       !span(device_capacities.data,capacity_bytes,4u)||
       host_ints.bytes<layout->i32_bytes||host_pointers.bytes<layout->i64_bytes||
       host_capacities.bytes<capacity_bytes||device_ints.bytes<layout->i32_bytes||
       device_pointers.bytes<layout->i64_bytes||device_capacities.bytes<capacity_bytes)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA upload spans do not cover packed tables");
    const struct {const void *p;uint64_t n;} ranges[]={
        {host_ints.data,layout->i32_bytes},{host_pointers.data,layout->i64_bytes},
        {host_capacities.data,capacity_bytes},
        {device_ints.data,layout->i32_bytes},{device_pointers.data,layout->i64_bytes},
        {device_capacities.data,capacity_bytes}};
    for(unsigned i=0;i<sizeof(ranges)/sizeof(ranges[0]);++i)
        for(unsigned j=0;j<i;++j)
            if(overlap(ranges[i].p,ranges[i].n,ranges[j].p,ranges[j].n))
                return fail(e,LIE_INVALID,"Qwen4Exp QSA upload spans overlap");
    if(!pointer_type(host_ints.data,cudaMemoryTypeHost)||
       !pointer_type(host_pointers.data,cudaMemoryTypeHost)||
       !pointer_type(host_capacities.data,cudaMemoryTypeHost))
        return fail(e,LIE_INVALID,"Qwen4Exp QSA upload sources must be pinned host spans");
    if(!pointer_type(device_ints.data,cudaMemoryTypeDevice)||
       !pointer_type(device_pointers.data,cudaMemoryTypeDevice)||
       !pointer_type(device_capacities.data,cudaMemoryTypeDevice))
        return fail(e,LIE_INVALID,"Qwen4Exp QSA upload destinations must be device spans");
    cudaStream_t queue=(cudaStream_t)stream;
    cudaError_t s=cudaMemcpyAsync(device_ints.data,host_ints.data,
        (size_t)layout->i32_bytes,cudaMemcpyHostToDevice,queue);
    if(s!=cudaSuccess)return cuda_fail(e,s);
    s=cudaMemcpyAsync(device_pointers.data,host_pointers.data,
        (size_t)layout->i64_bytes,cudaMemcpyHostToDevice,queue);
    if(s!=cudaSuccess)return cuda_fail(e,s);
    s=cudaMemcpyAsync(device_capacities.data,host_capacities.data,
        (size_t)capacity_bytes,cudaMemcpyHostToDevice,queue);
    if(s!=cudaSuccess)return cuda_fail(e,s);
    return LIE_OK;
}
