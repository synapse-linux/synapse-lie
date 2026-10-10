/* SPDX-License-Identifier: MIT */
#include "lie/cuda_embedding.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_embedding_layout(const lie_cuda_embedding_args *a,lie_cuda_embedding_sizes *s,lie_error *e) {
    if(!a || !s || a->abi_version!=LIE_CUDA_EMBEDDING_ABI || a->struct_bytes!=sizeof(*a) ||
       !a->rows || a->rows>65535 || !a->vocab || a->vocab>1048576 || !a->dims || a->dims>65536 || a->dims%32 ||
       !a->copies || a->copies>8 || (a->copies&(a->copies-1))) return bad(e,"Invalid embedding ABI or geometry");
    uint64_t n=(uint64_t)a->vocab*a->dims;
    *s=(lie_cuda_embedding_sizes){(uint64_t)a->rows*4,n/2,n/16,(uint64_t)a->rows*a->copies*a->dims*2};return LIE_OK;
}
lie_status lie_cuda_embedding_validate(const lie_cuda_embedding_args *a,lie_cuda_embedding_sizes *s,lie_error *e) {
    lie_status r=lie_cuda_embedding_layout(a,s,e);if(r!=LIE_OK)return r;
    if(!a->stream) return bad(e,"Missing embedding stream");
    const lie_cuda_span b[]={a->ids,a->words,a->scales,a->biases,a->output,a->status,a->upstream_status};
    const uint64_t n[]={s->ids,s->words,s->parameters,s->parameters,s->output,4,a->upstream_status.data?4u:0u};
    const unsigned alignment[]={4,4,2,2,16,4,4};
    for(unsigned i=0;i<7;++i) {
        uintptr_t p=(uintptr_t)b[i].data;
        if(!n[i]) { if(p || b[i].bytes)return bad(e,"Unused embedding guard must be empty");continue; }
        if(!p || p%alignment[i] || n[i]>b[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-p) return bad(e,"Invalid embedding span");
        for(unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)b[j].data;if(n[j] && p<q+n[j] && q<p+n[i]) return bad(e,"Embedding spans overlap"); }
    }
    return LIE_OK;
}
