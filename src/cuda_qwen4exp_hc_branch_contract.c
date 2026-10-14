/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_hc_branch_internal.h"
#include <stdint.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%alignment==0&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}

lie_status lie_cuda_qwen4exp_hc_branch_plan(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    lie_cuda_qwen4exp_hc_branch_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_HC_BRANCH_ABI||
       a->struct_bytes!=sizeof(*a)||
       (a->mode!=LIE_CUDA_QMM_DECODE&&a->mode!=LIE_CUDA_QMM_PREFILL)||!a->rows||a->rows>262140u||!a->stream)
        return invalid(e,"Invalid Qwen4Exp single-branch HC ABI or row count");
    const uint64_t r=a->rows,h=r*4u*2560u*2u,p=r*10u*4u*4u;
    *out=(lie_cuda_qwen4exp_hc_branch_sizes){.h=h,.hout=h,.pss=p,
        .inject=r*4u*2u,.branch=r*2560u*2u,.fault=4};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_hc_branch_validate(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    lie_cuda_qwen4exp_hc_branch_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_hc_branch_sizes z;
    lie_status s=lie_cuda_qwen4exp_hc_branch_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!span(a->h,z.h,16)||!span(a->hout,z.hout,16)||
       !span(a->pss,z.pss,4)||!span(a->inject,z.inject,2)||
       !span(a->branch,z.branch,16)||!span(a->fault,z.fault,4))
        return invalid(e,"Invalid Qwen4Exp single-branch HC span");
    const lie_cuda_span p[]={a->h,a->hout,a->pss,a->inject,a->branch,a->fault};
    const uint64_t n[]={z.h,z.hout,z.pss,z.inject,z.branch,z.fault};
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<i;++j) {
        if((i==1&&j==0&&a->h.data==a->hout.data&&z.h==z.hout))continue;
        if(overlap(p[i],n[i],p[j],n[j]))
            return invalid(e,"Qwen4Exp single-branch HC spans overlap");
    }
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_hc_branch_norm_validate(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    lie_cuda_qwen4exp_hc_branch_sizes b;
    lie_cuda_qwen4exp_hc_readout_sizes n;
    lie_status s=lie_cuda_qwen4exp_hc_branch_validate(a,&b,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_readout_validate(r,&n,e);if(s!=LIE_OK)return s;
    if(a->rows!=r->rows||a->stream!=r->stream||
       a->hout.data!=r->h.data||a->pss.data!=r->pss.data)
        return invalid(e,"Qwen4Exp fused HC write/norm requires ordered matching H/PSS outputs");
    const lie_cuda_span inputs[]={a->h,a->hout,a->pss,a->inject,a->branch,a->fault};
    const uint64_t bytes[]={b.h,b.hout,b.pss,b.inject,b.branch,b.fault};
    for(unsigned i=0;i<6u;++i)
        if(overlap(r->normed,n.normed_bytes,inputs[i],bytes[i]))
            return invalid(e,"Qwen4Exp fused HC normalized output overlaps branch storage");
    return LIE_OK;
}
