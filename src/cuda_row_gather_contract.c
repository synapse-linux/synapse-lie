/* SPDX-License-Identifier: MIT */
#include "lie/cuda_row_gather.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status limit(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_RESOURCE_LIMIT;
}
static int span(lie_cuda_span s,uint64_t bytes,uint32_t alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%alignment) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
lie_status lie_cuda_row_gather_validate(const lie_cuda_row_gather_args *a,
    lie_cuda_row_gather_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_ROW_GATHER_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->source_rows || !a->selected_rows ||
       a->selected_rows>a->source_rows || !a->row_elements ||
       (a->element_bytes!=2 && a->element_bytes!=4) ||
       a->clear_status>1 || !a->stream)
        return bad(e,"Invalid CUDA row gather geometry");
    uint64_t stride=(uint64_t)a->row_elements*a->element_bytes;
    uint64_t total=(uint64_t)a->selected_rows*a->row_elements;
    if(stride>UINT64_MAX/a->source_rows ||
       stride>UINT64_MAX/a->selected_rows ||
       total>(uint64_t)2147483647u*256u-255u)
        return limit(e,"CUDA row gather extent exceeds launch or byte capacity");
    uint64_t src=(uint64_t)a->source_rows*stride;
    uint64_t dst=(uint64_t)a->selected_rows*stride;
    uint64_t idx=(uint64_t)a->selected_rows*8;
    if(!span(a->source,src,a->element_bytes) ||
       !span(a->destination,dst,a->element_bytes) ||
       !span(a->indices,idx,8) || !span(a->status,4,4) ||
       overlap(a->source,src,a->destination,dst) ||
       overlap(a->indices,idx,a->source,src) ||
       overlap(a->indices,idx,a->destination,dst) ||
       overlap(a->status,4,a->source,src) ||
       overlap(a->status,4,a->destination,dst) ||
       overlap(a->status,4,a->indices,idx))
        return bad(e,"Invalid CUDA row gather buffer capacity or alias");
    *out=(lie_cuda_row_gather_sizes){src,idx,dst,4};return LIE_OK;
}
