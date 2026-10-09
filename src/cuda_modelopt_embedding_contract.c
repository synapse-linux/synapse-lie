/* SPDX-License-Identifier: MIT */
#include "lie/cuda_modelopt_embedding.h"
#include <stdint.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<=y?y-x<an:x-y<bn;
}
lie_status lie_cuda_modelopt_embedding_plan(const lie_cuda_modelopt_embedding_args *a,
                                            lie_cuda_modelopt_embedding_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->rows || !a->vocab || !a->dims || !a->copies ||
       a->rows>1048576 || a->vocab>1048576 || a->dims>1048576 ||
       a->copies>64 || a->dims%256 ||
       (uint64_t)a->rows*a->copies*a->dims>SIZE_MAX/2 ||
       (uint64_t)a->vocab*a->dims>SIZE_MAX/2)
        return fail(e,"Invalid ModelOpt BF16 embedding geometry");
    *out=(lie_cuda_modelopt_embedding_sizes){(uint64_t)a->rows*4,
        (uint64_t)a->vocab*a->dims*2,(uint64_t)a->rows*a->copies*a->dims*2,4};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_embedding_validate(const lie_cuda_modelopt_embedding_args *a,
                                                lie_cuda_modelopt_embedding_sizes *out,lie_error *e) {
    lie_cuda_modelopt_embedding_sizes z;
    lie_status s=lie_cuda_modelopt_embedding_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out || !a->stream || !span(a->ids,z.ids,4) ||
       !span(a->table,z.table,2) || !span(a->output,z.output,2) ||
       !span(a->status,z.status,4) ||
       overlap(a->output,z.output,a->ids,z.ids) ||
       overlap(a->output,z.output,a->table,z.table) ||
       overlap(a->output,z.output,a->status,z.status) ||
       overlap(a->status,z.status,a->ids,z.ids) ||
       overlap(a->status,z.status,a->table,z.table))
        return fail(e,"Invalid ModelOpt BF16 embedding GPU spans or stream");
    *out=z;return LIE_OK;
}
