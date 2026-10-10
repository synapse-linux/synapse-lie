/* SPDX-License-Identifier: MIT */
/* Exact original snapshot payload admission; no model data/SDK/arithmetic. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t a) {uintptr_t at=(uintptr_t)p;return at && !(at%a) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
lie_status lie_cuda_qwen_serial_kept_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_serial_options *o,
    uint32_t twin,uint32_t use_mtp,lie_cuda_qwen_serial_kept_sizes *out,lie_error *e) {
    if(!span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept_sizes)) || !span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_options)) ||
       overlap(out,sizeof(*out),o,sizeof(*o)) || use_mtp>1 || twin>1 || (use_mtp && twin))
        return fail(e,LIE_INVALID,"Invalid original serial kept-State admission");
    lie_cuda_qwen_serial_sizes owner;lie_status r=lie_cuda_qwen_serial_plan(host,o,twin,&owner,e);if(r!=LIE_OK)return r;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(overlap(out,sizeof(*out),c,sizeof(*c)) || (use_mtp && !owner.resources.state.state.has_mtp))
        return fail(e,LIE_INVALID,"Original serial kept-State MTP or destination is invalid");
    const lie_cuda_qwen_slot_layout *st=&owner.resources.state.state;
    lie_cuda_qwen_serial_kept_sizes s={.recurrent_bytes=st->rec.bytes/2,.convolution_bytes=st->conv.bytes,
        .ple_tail_bytes=st->ple_tail.bytes,.tail_bytes=use_mtp?(uint64_t)c->hidden*c->hc_streams*2:0,
        .metadata_bytes=sizeof(lie_cuda_qwen_serial_kept)};
    const uint64_t payload[]={s.recurrent_bytes,s.convolution_bytes,s.ple_tail_bytes,s.tail_bytes};
    for(unsigned i=0;i<4;++i) {
        if(payload[i]>UINT64_MAX-s.device_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original serial kept-State payload overflows its envelope");
        s.device_bytes+=payload[i];
    }
    if(s.device_bytes>SIZE_MAX || s.metadata_bytes>SIZE_MAX || s.device_bytes>o->resources.device_budget_bytes-owner.device_bytes ||
       s.metadata_bytes>o->resources.metadata_budget_bytes-owner.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial kept-State exceeds the complete controller envelope");
    *out=s;return LIE_OK;
}
