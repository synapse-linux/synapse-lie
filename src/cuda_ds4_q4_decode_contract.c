/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ds4_q4_decode.h"
#include <limits.h>
#include <stdio.h>
static lie_status bad(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Invalid DS4 Q4_0 decode geometry or spans");
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t n,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%alignment==0&&n<=s.bytes&&n<=SIZE_MAX&&n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return x<y?y-x<an:x-y<bn;
}
lie_status lie_cuda_ds4_q4_decode_plan(const lie_cuda_ds4_q4_decode_args *a,
    lie_cuda_ds4_q4_decode_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_DS4_Q4_DECODE_ABI||a->struct_bytes!=sizeof(*a)||
       !a->m||a->m>8||!a->n||a->n>INT_MAX||!a->k||a->k>INT_MAX||a->k%32||
       a->input_stride<a->k||a->input_stride>INT_MAX||a->output_f32>1)return bad(e);
    *out=(lie_cuda_ds4_q4_decode_sizes){
        ((uint64_t)(a->m-1)*a->input_stride+a->k)*2,
        (uint64_t)a->n*(a->k/32)*18,(uint64_t)a->m*a->n*(a->output_f32?4:2)};
    return LIE_OK;
}
lie_status lie_cuda_ds4_q4_decode_validate(const lie_cuda_ds4_q4_decode_args *a,
    lie_cuda_ds4_q4_decode_sizes *out,lie_error *e) {
    lie_cuda_ds4_q4_decode_sizes z;
    lie_status s=lie_cuda_ds4_q4_decode_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!out||!a->stream||!span(a->x,z.input_bytes,2)||!span(a->weights,z.weight_bytes,2)||
       !span(a->output,z.output_bytes,a->output_f32?4:2)||
       (a->guard.data?!span(a->guard,4,4):a->guard.bytes!=0)||
       overlap(a->x,z.input_bytes,a->weights,z.weight_bytes)||
       overlap(a->x,z.input_bytes,a->output,z.output_bytes)||
       overlap(a->weights,z.weight_bytes,a->output,z.output_bytes))return bad(e);
    if(a->guard.data&&(overlap(a->guard,4,a->x,z.input_bytes)||
       overlap(a->guard,4,a->weights,z.weight_bytes)||
       overlap(a->guard,4,a->output,z.output_bytes)))return bad(e);
    *out=z;return LIE_OK;
}
