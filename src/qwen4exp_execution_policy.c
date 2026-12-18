/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_admission.h"
#include <stdio.h>

lie_cuda_qwen4exp_admission_options lie_cuda_qwen4exp_policy_defaults(void) {
    return (lie_cuda_qwen4exp_admission_options){
        .context=262144u,.chunk=2048u,.sessions=1u,.kv_bits=8u,.io_workers=64u,
        .expert_decode_grouped=1u,.shared_expert_fusion=2u,
        .gdn_projection_fusion=3u,.qsa_projection_fusion=3u,.ple_read_ahead=1u,
        .packed_gate_up_prefill=1u,.packed_down_prefill=1u,
        .packed_expert_decode=3u,.packed_dense_decode=1u,
        .packed_joint_decode=LIE_QWEN4EXP_PACKED_JOINT_AUTO,
        .fp8_prefill_budget=0};
}

lie_status lie_cuda_qwen4exp_policy_resolve(
    const lie_cuda_qwen4exp_admission_options *input,
    lie_cuda_qwen4exp_admission_options *out,lie_error *e) {
    if(!input||!out||
       (input->kv_bits!=0u&&input->kv_bits!=4u&&input->kv_bits!=8u)||
       input->expert_decode_grouped>1u||input->shared_expert_fusion>3u||
       input->gdn_projection_fusion>3u||input->qsa_projection_fusion>3u||
       input->ple_read_ahead>1u||input->packed_gate_up_prefill>1u||
       input->packed_down_prefill>1u||input->packed_expert_decode>3u||
       input->packed_dense_decode>1u||
       input->packed_joint_decode>LIE_QWEN4EXP_PACKED_JOINT_AUTO) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid Qwen4Exp execution policy");
        return LIE_INVALID;
    }
    if(input->fp8_prefill_budget) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Lossy Q8-to-FP8 model weight requantization is prohibited");
        return LIE_UNSUPPORTED;
    }
    lie_cuda_qwen4exp_admission_options resolved=*input;
    const uint32_t joined=resolved.packed_dense_decode&&
        ((resolved.gdn_projection_fusion|resolved.qsa_projection_fusion)&2u);
    if(resolved.packed_joint_decode==LIE_QWEN4EXP_PACKED_JOINT_AUTO)
        resolved.packed_joint_decode=!!joined;
    else if(resolved.packed_joint_decode&&!joined) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Packed joint decode requires packed dense weights and decode projection fusion");
        return LIE_INVALID;
    }
    *out=resolved;
    return LIE_OK;
}
