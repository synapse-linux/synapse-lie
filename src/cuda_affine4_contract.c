/* SPDX-License-Identifier: MIT */
#include "lie/cuda_affine4.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_affine4_expand_layout(const lie_cuda_affine4_expand_args *a,lie_cuda_affine4_expand_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || !a->columns || a->rows>1048576 || a->columns>1048576 || a->columns%32 ||
        (uint64_t)a->rows*a->columns>(uint64_t)2147483647*256)
        return bad(e,"Invalid CUDA affine4 expansion geometry");
    uint64_t n=(uint64_t)a->rows*a->columns;*s=(lie_cuda_affine4_expand_sizes){n/2,n/16,n*2};return LIE_OK;
}
lie_status lie_cuda_affine4_expand_validate(const lie_cuda_affine4_expand_args *a,lie_cuda_affine4_expand_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_affine4_expand_layout(a,s,e);if (status!=LIE_OK) return status;
    if (!a->stream) return bad(e,"Missing CUDA affine4 expansion stream");
    const lie_cuda_span b[]={a->words,a->scales,a->biases,a->output};const uint64_t n[]={s->words,s->parameters,s->parameters,s->output};const unsigned align[]={4,2,2,2};
    for (unsigned i=0;i<4;++i) {
        uintptr_t p=(uintptr_t)b[i].data;
        if (!p || p%align[i] || n[i]>b[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-p) return bad(e,"Invalid CUDA affine4 expansion span");
        for (unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)b[j].data;if (p<q+n[j] && q<p+n[i]) return bad(e,"CUDA affine4 expansion spans overlap"); }
    }
    return LIE_OK;
}
