/* SPDX-License-Identifier: MIT */
#include "lie/cuda_hc_write_norm.h"
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_hc_write_norm_layout(const lie_cuda_hc_write_norm_args *a,lie_cuda_hc_write_norm_sizes *z,lie_error *e) {
    if(!a || !z || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->writeback.mode>4 ||
       !isfinite(a->epsilon) || a->epsilon<=0)return bad(e,"Invalid HC write/norm ABI or epsilon");
    lie_cuda_hc_writeback_args w=a->writeback;if(w.mode==4)w.mode=3;
    lie_cuda_hc_writeback_sizes s;lie_status r=lie_cuda_hc_writeback_layout(&w,&s,e);if(r!=LIE_OK)return r;
    *z=(lie_cuda_hc_write_norm_sizes){s,(uint64_t)w.dims*w.streams*4,s.h,(uint64_t)w.rows*w.dims*w.streams/32*4};return LIE_OK;
}
lie_status lie_cuda_hc_write_norm_validate(const lie_cuda_hc_write_norm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_hc_write_norm_sizes z;lie_status r=lie_cuda_hc_write_norm_layout(a,&z,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_args w=a->writeback;if(w.mode==4)w.mode=3;
    r=lie_cuda_hc_writeback_guard_validate(&w,guard,e);if(r!=LIE_OK)return r;
    const lie_cuda_span spans[]={w.h,w.hout,w.pss,w.branch,w.inject,w.y,w.weights,guard,a->scale,a->normed,a->sums};
    const uint64_t bytes[]={z.writeback.h,z.writeback.h,z.writeback.pss,z.writeback.branch,z.writeback.inject,z.writeback.y,z.writeback.weights,4,z.scale,z.normed,z.sums};
    const unsigned align[]={16,16,4,w.mode==1?2u:4u,2,w.y_f32?4u:2u,4,4,4,16,4};
    for(unsigned i=8;i<11;++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if(!p || p%align[i] || bytes[i]>spans[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-p)
            return bad(e,"Invalid HC write/norm normalization loan");
        for(unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)spans[j].data;
            if(bytes[j] && p<q+bytes[j] && q<p+bytes[i])return bad(e,"HC write/norm loans overlap");
        }
    }
    return LIE_OK;
}
uint64_t lie_cuda_hc_write_norm_scratch_bytes(void) {
    const uint64_t lengths[]={143360,40960,56,35840,215040,322560,252,
                             143360,1120,143360,8960,143360,1120,143360,8960,4,4};
    uint64_t n=0;for(unsigned i=0;i<sizeof(lengths)/sizeof(*lengths);++i)n=((n+15)&~UINT64_C(15))+lengths[i];return n;
}
