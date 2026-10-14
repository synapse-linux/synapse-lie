/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc.h"
#include <assert.h>
#include "lie/cuda_qwen4exp_hc_policy.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { H_BYTES=4*2560*2, PSS_BYTES=10*4*4, INJECT_BYTES=4*2,
    EXPERT_BYTES=11*2560*2, ROUTE_BYTES=11*4, LOGIT_BYTES=513*4 };

static _Alignas(256) uint8_t h[H_BYTES];
static _Alignas(256) uint8_t pss[PSS_BYTES];
static _Alignas(256) uint8_t inject[INJECT_BYTES];
static _Alignas(256) uint8_t expert_outputs[EXPERT_BYTES*2u];
static _Alignas(256) uint8_t route_weights[ROUTE_BYTES];
static _Alignas(256) uint8_t logits[LOGIT_BYTES];
static _Alignas(256) uint8_t fault[4];

int main(void) {
    /* Same short geometry, distinct phase: never dispatch decode for a tail. */
    for(unsigned rows=1;rows<=9;++rows) {
        assert(!lie_cuda_qwen4exp_hc_policy_selected(1,rows,LIE_CUDA_QMM_PREFILL));
        assert(lie_cuda_qwen4exp_hc_policy_selected(1,rows,LIE_CUDA_QMM_DECODE)==(rows<=8));
        assert(lie_cuda_qwen4exp_hc_policy_selected(2,rows,LIE_CUDA_QMM_PREFILL));
        assert(!lie_cuda_qwen4exp_hc_policy_selected(0,rows,LIE_CUDA_QMM_DECODE));
    }
    assert(!lie_cuda_qwen4exp_hc_policy_selected(2,0,LIE_CUDA_QMM_DECODE));
    assert(!lie_cuda_qwen4exp_hc_policy_selected(2,1,(lie_cuda_qmm_mode)9));
    const int stream_token = 0;
    lie_cuda_qwen4exp_hc_grouped_args args = {
        .abi_version=LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI,
        .struct_bytes=sizeof(args),.rows=1,.stream=(void *)&stream_token,
        .h={h,sizeof(h)},.hout={h,sizeof(h)},.pss={pss,sizeof(pss)},
        .inject={inject,sizeof(inject)},
        .expert_outputs={expert_outputs,EXPERT_BYTES},
        .route_weights={route_weights,sizeof(route_weights)},
        .logits={logits,sizeof(logits)},.fault={fault,sizeof(fault)}};
    lie_cuda_qwen4exp_hc_grouped_sizes sizes={0};
    lie_error error={0};
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_OK);
    assert(sizes.h==sizeof(h)&&sizes.pss==sizeof(pss));
    assert(sizes.inject==sizeof(inject)&&sizes.expert_outputs==EXPERT_BYTES);
    assert(sizes.route_weights==sizeof(route_weights)&&sizes.logits==sizeof(logits));
    assert(sizes.fault==sizeof(fault));
    args.abi_version=2u;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    args.abi_version=LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI;

    args.mode=(lie_cuda_qmm_mode)9;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    args.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_OK);
    args.mode=LIE_CUDA_QMM_DECODE;
    args.expert_output_f32=1u;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    args.expert_outputs.bytes=sizeof(expert_outputs);
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_OK);
    assert(sizes.expert_outputs==sizeof(expert_outputs));
    args.expert_outputs.data=expert_outputs+2u;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    args.expert_outputs.data=expert_outputs;
    args.expert_output_f32=2u;
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    args.expert_output_f32=0u;args.expert_outputs.bytes=EXPERT_BYTES;

    args.logits.bytes--;
    memset(&error,0,sizeof(error));
    assert(lie_cuda_qwen4exp_hc_grouped_validate(&args,&sizes,&error)==LIE_INVALID);
    assert(strstr(error.message,"'logits'")!=NULL);
    assert(strstr(error.message,"capacity=2051")!=NULL);
    assert(strstr(error.message,"required=2052")!=NULL);
    puts("Qwen4Exp grouped HC span diagnostics passed");
    return 0;
}
