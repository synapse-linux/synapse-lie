/* SPDX-License-Identifier: MIT */
#include "lie/cuda_sampling.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_sampling_plan(uint32_t vocab,lie_cuda_sampling_sizes *out,lie_error *e) {
    if(!vocab || vocab>INT32_MAX || !out)return fail(e,"Invalid CUDA sampling vocabulary");
    uint32_t tiles=(vocab+1023u)/1024u;
    /* Each tile uses 580 bytes, so odd tile counts need tail padding before
     * another request's scratch. Kernels retain their original tile offsets;
     * only workspace extent is rounded to the required 8-byte alignment. */
    uint64_t scratch=(uint64_t)tiles*(LIE_CUDA_SAMPLING_CANDIDATES*8u+4u);
    scratch=(scratch+7u)&~UINT64_C(7);
    *out=(lie_cuda_sampling_sizes){scratch,sizeof(lie_cuda_sampling_result),tiles};return LIE_OK;
}
lie_status lie_cuda_sampling_supported(uint32_t vocab,const lie_sampling *s,uint32_t *out,lie_error *e) {
    if(!s || !out || !vocab || vocab>INT32_MAX || !isfinite(s->temperature) || !isfinite(s->top_p) || s->top_p<0 || s->top_p>1)return fail(e,"Invalid CUDA sampling configuration");
    uint32_t k=!s->top_k || s->top_k>vocab?vocab:s->top_k;
    *out=s->temperature<=0 || k<=LIE_CUDA_SAMPLING_TOP_K;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,unsigned align) { uintptr_t p=(uintptr_t)s.data;return p && !(p%align) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p; }
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) { uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return x<y+m && y<x+n; }
lie_status lie_cuda_sampling_validate(const lie_cuda_sampling_args *a,lie_cuda_sampling_sizes *s,lie_error *e) {
    if(!a || !s || a->abi_version!=LIE_CUDA_SAMPLING_ABI || a->struct_bytes!=sizeof(*a) || !a->stream)return fail(e,"Invalid CUDA sampling ABI or stream");
    lie_status r=lie_cuda_sampling_plan(a->vocab,s,e);if(r!=LIE_OK)return r;
    uint32_t supported;r=lie_cuda_sampling_supported(a->vocab,&a->sampling,&supported,e);if(r!=LIE_OK)return r;
    if(!supported)return fail(e,"CUDA sampling requires greedy or effective top-k at most 64");
    uint64_t row=(uint64_t)a->vocab*2;
    if(!span(a->logits,row,2) || !span(a->scratch,s->scratch_bytes,8) || !span(a->output,s->output_bytes,4) ||
       overlap(a->logits,row,a->scratch,s->scratch_bytes) || overlap(a->logits,row,a->output,s->output_bytes) || overlap(a->scratch,s->scratch_bytes,a->output,s->output_bytes))return fail(e,"Invalid CUDA sampling buffers");
    return LIE_OK;
}
