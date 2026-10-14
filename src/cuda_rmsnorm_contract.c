/* SPDX-License-Identifier: MIT */
#include "lie/cuda_rmsnorm.h"
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static lie_status spans(const lie_cuda_span *b,const uint64_t *n,const unsigned *align,unsigned count,void *stream,lie_error *e) {
    if(!stream)return bad(e,"Missing normalization stream");
    for(unsigned i=0;i<count;++i) {
        uintptr_t p=(uintptr_t)b[i].data;
        if(!n[i]) {if(p || b[i].bytes)return bad(e,"Unused normalization guard must be empty");continue;}
        if(!p || p%align[i] || n[i]>b[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-p)
            return bad(e,"Invalid normalization span");
        for(unsigned j=0;j<i;++j) {
            uintptr_t q=(uintptr_t)b[j].data;
            if(n[j] && p<q+n[j] && q<p+n[i])return bad(e,"Normalization spans overlap");
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_rmsnorm_layout(const lie_cuda_rmsnorm_args *a,lie_cuda_rmsnorm_sizes *z,lie_error *e) {
    if(!a || !z || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535 ||
       !a->dims || a->dims>524288 || a->input_stride<a->dims || !isfinite(a->epsilon) || a->epsilon<=0)
        return bad(e,"Invalid RMS normalization ABI or geometry");
    uint32_t g=a->group?a->group:a->dims;
    if(g<1024 || g>65536 || g%32 || a->dims%g)return bad(e,"Unsupported RMS normalization group");
    uint32_t block=1024;while(block<g)block*=2;
    *z=(lie_cuda_rmsnorm_sizes){.group=g,.block=block,.warps=g>4096?8:4,
        .input=((uint64_t)(a->rows-1)*a->input_stride+a->dims)*2,.scale=(uint64_t)a->dims*4,
        .output=(uint64_t)a->rows*a->dims*2,.sums=(uint64_t)a->rows*(a->dims/32)*4};
    return LIE_OK;
}
lie_status lie_cuda_rmsnorm_validate(const lie_cuda_rmsnorm_args *a,lie_cuda_rmsnorm_sizes *z,lie_error *e) {
    lie_status s=lie_cuda_rmsnorm_layout(a,z,e);if(s!=LIE_OK)return s;
    const lie_cuda_span b[]={a->input,a->scale,a->output,a->sums,a->status,a->upstream_status};
    const uint64_t n[]={z->input,z->scale,z->output,z->sums,4,a->upstream_status.data?4u:0u};
    const unsigned alignment[]={2,4,2,4,4,4};
    return spans(b,n,alignment,6,a->stream,e);
}
lie_status lie_cuda_stream_add_layout(const lie_cuda_stream_add_args *a,lie_cuda_stream_add_sizes *z,lie_error *e) {
    if(!a || !z || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535 ||
       !a->dims || a->dims>65536 || a->dims%256 || !a->streams || a->streams>8 || (a->streams&(a->streams-1)))
        return bad(e,"Invalid stream addition ABI or geometry");
    uint64_t n=(uint64_t)a->rows*a->dims*2;*z=(lie_cuda_stream_add_sizes){n,n*a->streams,n*a->streams};return LIE_OK;
}
lie_status lie_cuda_stream_add_validate(const lie_cuda_stream_add_args *a,lie_cuda_stream_add_sizes *z,lie_error *e) {
    lie_status s=lie_cuda_stream_add_layout(a,z,e);if(s!=LIE_OK)return s;
    const lie_cuda_span b[]={a->embedding,a->hidden,a->output,a->status,a->upstream_status};
    const uint64_t n[]={z->embedding,z->hidden,z->output,4,a->upstream_status.data?4u:0u};
    const unsigned alignment[]={2,2,2,4,4};
    return spans(b,n,alignment,5,a->stream,e);
}
