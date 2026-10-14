/* SPDX-License-Identifier: MIT */
#include "lie/cuda_hc_prefill.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_hc_prefill_upmix_layout(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_hc_prefill_upmix_sizes *s,lie_error *e) {
    if(!a || !s || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535 ||
       !a->dims || a->dims>65536 || a->dims%128 || !a->streams || a->streams>8 || (a->streams&(a->streams-1)) ||
       !a->low || a->low>4096 || a->low%32 || a->store_up>1)return bad(e,"Invalid prefill HC upmix geometry or ABI");
    uint64_t r=a->rows,d=a->dims,k=a->low,n=d*a->streams;
    *s=(lie_cuda_hc_prefill_upmix_sizes){{r*k*2,n*k/2,n*(k/32)*2,n*(k/32)*2,
        r*n*2,a->store_up?r*n*2:0,r*d*2,r*(d/32)*4}};return LIE_OK;
}
lie_status lie_cuda_hc_prefill_upmix_validate(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_hc_prefill_upmix_sizes sizes;lie_status r=lie_cuda_hc_prefill_upmix_layout(a,&sizes,e);if(r!=LIE_OK)return r;
    uintptr_t g=(uintptr_t)guard.data;
    if(!a->stream || !g || g%4 || guard.bytes<4 || g>UINTPTR_MAX-4)return bad(e,"Invalid prefill HC stream or upstream guard");
    for(unsigned i=0;i<LIE_HC_PREFILL_BUFFER_COUNT;++i) {
        uintptr_t p=(uintptr_t)a->buffers[i].data;uint64_t n=sizes.bytes[i];
        unsigned alignment=i==LIE_HC_PREFILL_SUMS?4:16;
        if(!n) { if(p || a->buffers[i].bytes)return bad(e,"Unused prefill HC span must be empty");continue; }
        if(!p || p%alignment || n>a->buffers[i].bytes || n>SIZE_MAX || n>UINTPTR_MAX-p)return bad(e,"Invalid prefill HC span");
        if(p<g+4 && g<p+n)return bad(e,"Prefill HC guard overlaps operand");
        for(unsigned j=0;j<i;++j) {
            uintptr_t q=(uintptr_t)a->buffers[j].data;
            if(sizes.bytes[j] && p<q+sizes.bytes[j] && q<p+n)return bad(e,"Prefill HC spans overlap");
        }
    }
    return LIE_OK;
}
