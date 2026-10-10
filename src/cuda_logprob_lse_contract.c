/* SPDX-License-Identifier: MIT */
/* Original TensorFold17c73e18 cuda.logprobs geometry; metadata only. */
#include "lie/cuda_logprob_lse.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int image(const lie_cuda_logprob_lse_image *b) {
    uintptr_t at=(uintptr_t)b->data;
    return b->data && b->bytes>=64 && b->bytes<=UINT64_C(16777216) && b->bytes<=UINTPTR_MAX-at &&
        b->symbol[0] && memchr(b->symbol,0,sizeof(b->symbol)) && b->warps==4 && b->ctas==1 && b->shared_bytes<=INT32_MAX && b->arguments>=2 && b->arguments<=4;
}
lie_status lie_cuda_logprob_lse_plan(const lie_cuda_logprob_lse_bundle *b,uint32_t rows,lie_cuda_logprob_lse_sizes *out,lie_error *e) {
    if(!b || !out || b->abi_version!=LIE_CUDA_LOGPROB_LSE_ABI || b->struct_bytes!=sizeof(*b) || !b->columns || b->columns>INT32_MAX ||
       b->stride<b->columns || !b->sm || !rows || rows>65535 || !image(&b->parts) || !image(&b->finish) ||
       memcmp(b->source_sha256,LIE_CUDA_LOGPROB_LSE_SOURCE_SHA256,sizeof(b->source_sha256)))
        return fail(e,"Invalid original raw-logprob kernel bundle or shape");
    uint32_t width=(uint32_t)(UINT64_C(134217728)/(48*(uint64_t)b->columns));if(!width)width=1;
    if(rows>width)return fail(e,"Raw-logprob batch exceeds the original128MiB width");
    uint32_t tiles=(b->columns-1)/1024+1,block=1;while(block<tiles)block*=2;
    lie_cuda_logprob_lse_sizes z={rows,b->columns,b->stride,tiles,block,width,
        ((uint64_t)(rows-1)*b->stride+b->columns)*2,(uint64_t)rows*tiles*8,(uint64_t)rows*4};
    if(z.input_bytes>INT32_MAX || z.parts_bytes>INT32_MAX || z.lse_bytes>INT32_MAX)
        return fail(e,"Original raw-logprob artifact requires32-bit pointer-range specialization");
    *out=z;return LIE_OK;
}
