/* SPDX-License-Identifier: MIT */
/* Host loan/order checks only; fake spans never execute numerical inference. */
#include "cuda_qwen4exp_hc_branch_internal.h"
#include <assert.h>
#include <stdint.h>

static unsigned calls;
static lie_cuda_span span(uintptr_t p,uint64_t n) {return (lie_cuda_span){(void *)p,n};}
static lie_cuda_qwen4exp_tensor_view view(uint32_t type,uint32_t k,uint32_t n,
    uintptr_t p,uint64_t bytes) {
    return (lie_cuda_qwen4exp_tensor_view){.type=type,.rank=2,.dimensions={k,n},
        .encoded={(void *)p,bytes}};
}
lie_status lie_cuda_qwen4exp_hc_branch_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *a,lie_error *e) {
    (void)a;(void)e;assert(0);return LIE_INVALID;
}
lie_status lie_cuda_qwen4exp_hc_branch_norm_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;assert(a->hout.data==r->h.data&&a->pss.data==r->pss.data);
    assert(a->stream==r->stream);++calls;return LIE_OK;
}
int main(void) {
    lie_cuda_qwen4exp_hc_branch_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_BRANCH_ABI,.struct_bytes=sizeof(a),
        .rows=1u,.stream=(void *)(uintptr_t)0x10,
        .h=span(0x8000000,20480),.hout=span(0x8100000,20480),
        .pss=span(0x8200000,160),.inject=span(0x8300000,8),
        .branch=span(0x8400000,5120),.fault=span(0x8500000,4)};
    lie_cuda_qwen4exp_hc_readout_args r={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,.struct_bytes=sizeof(r),
        .rows=1u,.epsilon=1e-6f,.stream=a.stream,
        .norm=view(LIE_GGUF_F32,2560,4,0x10000,40960),
        .down=view(LIE_GGUF_Q8_0,10240,320,0x20000,3481600),
        .up=view(LIE_GGUF_Q8_0,320,10240,0x400000,3481600),
        .h=a.hout,.pss=a.pss,.normed=span(0x8600000,20480),
        .down_logits=span(0x8700000,1280),.activations=span(0x8800000,640),
        .mixed=span(0x8900000,5120)};
    const lie_cuda_qwen4exp_hc_branch_args original=a;
    const lie_cuda_qwen4exp_hc_readout_args next=r;
    lie_error e={0};
    lie_cuda_qwen4exp_hc_branch_sizes shape;
    a.mode=(lie_cuda_qmm_mode)9;
    assert(lie_cuda_qwen4exp_hc_branch_plan(&a,&shape,&e)==LIE_INVALID);
    a.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_hc_branch_plan(&a,&shape,&e)==LIE_OK);
    a=original;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_OK&&calls==1u);
    a.hout=a.h;r.h=a.h;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_OK&&calls==2u);
    a=original;r=next;r.h=a.h;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    r=next;r.stream=(void *)(uintptr_t)0x20;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    r=next;r.normed.data=a.branch.data;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    r=next;r.normed.data=a.fault.data;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    r=next;r.normed.bytes--;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    r=next;a.fault.data=(char *)a.fault.data+1;
    assert(lie_cuda_qwen4exp_hc_branch_norm_enqueue(&a,&r,&e)==LIE_INVALID);
    assert(calls==2u);
    return 0;
}
