/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_hc_internal.h"
#include <stdint.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    const uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}

lie_status lie_cuda_qwen4exp_hc_grouped_norm_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    lie_cuda_qwen4exp_hc_grouped_sizes b;
    lie_cuda_qwen4exp_hc_readout_sizes n;
    lie_status s=lie_cuda_qwen4exp_hc_grouped_validate(a,&b,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_readout_validate(r,&n,e);if(s!=LIE_OK)return s;
    if(a->rows!=r->rows||a->stream!=r->stream||
       a->hout.data!=r->h.data||a->pss.data!=r->pss.data)
        return invalid(e,"Qwen4Exp fused grouped HC write/norm requires matching ordered H/PSS outputs");
    const lie_cuda_span inputs[]={a->h,a->hout,a->pss,a->inject,
        a->expert_outputs,a->route_weights,a->logits,a->fault};
    const uint64_t bytes[]={b.h,b.h,b.pss,b.inject,
        b.expert_outputs,b.route_weights,b.logits,b.fault};
    for(unsigned i=0;i<8u;++i)
        if(overlap(r->normed,n.normed_bytes,inputs[i],bytes[i]))
            return invalid(e,"Qwen4Exp fused grouped HC normalized output overlaps live MoE storage");
    return LIE_OK;
}
