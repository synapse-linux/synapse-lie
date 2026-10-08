/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/bf16.py split_k/matmul shape policy.
 * The pinned Python source is MIT; C17 admission and accounting are LIE-owned. */
#include "lie/cuda_qwen_bf16_mm.h"
#include <limits.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_qwen_bf16_mm_plan(const lie_cuda_qwen_bf16_mm_args *a,lie_cuda_qwen_bf16_mm_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_QWEN_BF16_MM_ABI || a->struct_bytes!=sizeof(*a) ||
       !a->m || !a->n || !a->k || a->m>INT_MAX || a->n>INT_MAX || a->k>INT_MAX ||
       a->input_stride<a->k || a->input_stride>INT_MAX || a->k%64 ||
       a->output_f32>1 || a->split_k>65535u)
        return invalid(e,"Invalid Qwen BF16 matmul ABI or dimensions");
    const uint32_t tiles=(a->n+63u)/64u,blocks=a->k/64u;
    uint32_t sk=1;
    while(sk<32 && (uint64_t)tiles*sk<160 && blocks%(sk*2)==0 && blocks/(sk*2)>=1)sk*=2;
    if(a->split_k) {
        if(blocks%a->split_k)
            return invalid(e,"Qwen BF16 split-K requires whole K blocks");
        sk=a->split_k;
    }
    uint32_t bm=a->m>128?128:16,gm=(a->m+bm-1)/bm,gn=tiles;
    uint64_t elements=(uint64_t)a->m*a->n;
    if(gn>65535u || elements>(uint64_t)INT_MAX*1024u || elements>SIZE_MAX/(4u*sk) ||
       (uint64_t)(a->m-1)*a->input_stride+a->k>SIZE_MAX/2 ||
       (uint64_t)a->n*a->k>SIZE_MAX/2)
        return invalid(e,"Qwen BF16 matmul byte extent overflows");
    *out=(lie_cuda_qwen_bf16_mm_sizes){
        .split_k=sk,.block_m=bm,.block_n=64,.block_k=64,.grid_m=gm,.grid_n=gn,
        .input_bytes=((uint64_t)(a->m-1)*a->input_stride+a->k)*2,
        .weight_bytes=(uint64_t)a->n*a->k*2,
        .output_bytes=elements*(a->output_f32?4:2),
        .partial_bytes=sk>1?(uint64_t)sk*elements*4:0
    };
    return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t size,unsigned align) {
    uintptr_t at=(uintptr_t)s.data;
    return at && at%align==0 && size<=s.bytes && size<=SIZE_MAX && size<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t as,lie_cuda_span b,uint64_t bs) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return as && bs && (x<y?y-x<as:x-y<bs);
}
lie_status lie_cuda_qwen_bf16_mm_validate(const lie_cuda_qwen_bf16_mm_args *a,lie_cuda_qwen_bf16_mm_sizes *out,lie_error *e) {
    lie_cuda_qwen_bf16_mm_sizes s;lie_status status=lie_cuda_qwen_bf16_mm_plan(a,&s,e);
    if(status!=LIE_OK)return status;
    if(!a->stream || !span(a->x,s.input_bytes,2) || !span(a->weights,s.weight_bytes,2) ||
       !span(a->output,s.output_bytes,a->output_f32?4:2) ||
       (s.partial_bytes?!span(a->partials,s.partial_bytes,4):(a->partials.data || a->partials.bytes)))
        return invalid(e,"Invalid Qwen BF16 matmul stream or loan");
    if(overlap(a->x,s.input_bytes,a->weights,s.weight_bytes) ||
       overlap(a->output,s.output_bytes,a->x,s.input_bytes) ||
       overlap(a->output,s.output_bytes,a->weights,s.weight_bytes) ||
       (s.partial_bytes && (overlap(a->partials,s.partial_bytes,a->x,s.input_bytes) ||
                            overlap(a->partials,s.partial_bytes,a->weights,s.weight_bytes) ||
                            overlap(a->partials,s.partial_bytes,a->output,s.output_bytes))))
        return invalid(e,"Qwen BF16 matmul loans overlap");
    *out=s;return LIE_OK;
}
