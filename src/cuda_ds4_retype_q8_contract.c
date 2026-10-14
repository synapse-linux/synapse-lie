/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ds4_retype_q8.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Invalid DS4 F16 to Q8 staging geometry or spans");
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,unsigned align) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%align==0&&n<=s.bytes&&n<=SIZE_MAX&&n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<y?y-x<an:x-y<bn;
}
lie_status lie_cuda_ds4_retype_q8_plan(const lie_cuda_ds4_retype_q8_args *a,
    lie_cuda_ds4_retype_q8_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_DS4_RETYPE_Q8_ABI||
       a->struct_bytes!=sizeof(*a)||!a->rows||!a->columns||a->columns%32u)return bad(e);
    const uint64_t n=(uint64_t)a->rows*a->columns;
    if(n>UINT64_MAX/2u)return bad(e);
    *out=(lie_cuda_ds4_retype_q8_sizes){n*2u,(n/32u)*34u,n/32u};
    return LIE_OK;
}
lie_status lie_cuda_ds4_retype_q8_validate(const lie_cuda_ds4_retype_q8_args *a,
    lie_cuda_ds4_retype_q8_sizes *out,lie_error *e) {
    lie_cuda_ds4_retype_q8_sizes z;
    lie_status s=lie_cuda_ds4_retype_q8_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out||!a->stream||!span(a->f16,z.source_bytes,2)||!span(a->q8,z.output_bytes,2)||
       !span(a->fault,4,4)||overlap(a->f16,z.source_bytes,a->q8,z.output_bytes)||
       overlap(a->f16,z.source_bytes,a->fault,4)||overlap(a->q8,z.output_bytes,a->fault,4))return bad(e);
    *out=z;return LIE_OK;
}
