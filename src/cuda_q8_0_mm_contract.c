/* SPDX-License-Identifier: MIT */
#include "lie/cuda_q8_0_mm.h"
#include <limits.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span_valid(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && bytes<=s.bytes && bytes<=SIZE_MAX &&
           bytes<=UINTPTR_MAX-p;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<y?y-x<an:x-y<bn);
}

lie_status lie_cuda_q8_0_mm_plan(const lie_cuda_q8_0_mm_args *a,
                                  lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_Q8_0_MM_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->m || !a->n || !a->k ||
       a->m>262140u || a->n>INT_MAX || a->k>INT_MAX ||
       a->input_stride<a->k || a->input_stride>INT_MAX || a->k%32 ||
       a->output_f32>1)
        return invalid(e,"Invalid Q8_0 matmul ABI, dimensions, stride or format");
    const uint64_t blocks=a->k/32u;
    if(blocks>UINT64_MAX/34u)return invalid(e,"Q8_0 row extent overflows");
    const uint64_t row_bytes=blocks*34u;
    if(a->n>UINT64_MAX/row_bytes)return invalid(e,"Q8_0 weight extent overflows");
    const uint64_t weight_bytes=(uint64_t)a->n*row_bytes;
    const uint64_t last_input=(uint64_t)(a->m-1u)*a->input_stride+a->k;
    const uint64_t elements=(uint64_t)a->m*a->n;
    if(last_input>UINT64_MAX/2u || elements>UINT64_MAX/(a->output_f32?4u:2u))
        return invalid(e,"Q8_0 matmul operand extent overflows");
    const uint64_t input_bytes=last_input*2u;
    const uint64_t output_bytes=elements*(a->output_f32?4u:2u);
    if(weight_bytes>SIZE_MAX || input_bytes>SIZE_MAX || output_bytes>SIZE_MAX)
        return invalid(e,"Q8_0 matmul exceeds addressable memory");
    const uint32_t rows_per_cta=a->m>=16u?16u:4u;
    *out=(lie_cuda_q8_0_mm_sizes){
        .input_bytes=input_bytes,.weight_bytes=weight_bytes,.output_bytes=output_bytes,
        .rows_per_cta=rows_per_cta,
        .grid_m=(a->m+rows_per_cta-1u)/rows_per_cta,.grid_n=(a->n+3u)/4u
    };
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_validate(const lie_cuda_q8_0_mm_args *a,
                                      lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    lie_cuda_q8_0_mm_sizes s;
    lie_status status=lie_cuda_q8_0_mm_plan(a,&s,e);
    if(status!=LIE_OK)return status;
    if(!a->stream || !span_valid(a->x,s.input_bytes,2) ||
       !span_valid(a->weights,s.weight_bytes,2) ||
       !span_valid(a->output,s.output_bytes,a->output_f32?4u:2u))
        return invalid(e,"Invalid Q8_0 matmul stream or buffer loan");
    if(overlaps(a->x,s.input_bytes,a->weights,s.weight_bytes) ||
       overlaps(a->output,s.output_bytes,a->x,s.input_bytes) ||
       overlaps(a->output,s.output_bytes,a->weights,s.weight_bytes))
        return invalid(e,"Q8_0 matmul buffers overlap");
    *out=s;
    return LIE_OK;
}

lie_status lie_cuda_q8_0_mm_guard_validate(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,lie_cuda_q8_0_mm_sizes *out,lie_error *e) {
    lie_cuda_q8_0_mm_sizes s;
    lie_status status=lie_cuda_q8_0_mm_validate(a,&s,e);
    if(status!=LIE_OK)return status;
    if(!span_valid(guard,4,4)||overlaps(guard,4,a->x,s.input_bytes)||
       overlaps(guard,4,a->weights,s.weight_bytes)||
       overlaps(guard,4,a->output,s.output_bytes))
        return invalid(e,"Invalid Q8_0 upstream status span");
    if(out)*out=s;
    return LIE_OK;
}
