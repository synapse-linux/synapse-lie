/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"

lie_status lie_cuda_qwen4exp_hc_readout_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_hc_readout_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    if(lie_cuda_qwen4exp_hc_readout_fused_eligible(a)) {
        st=lie_cuda_qwen4exp_hc_fused_norm_down(a,e);
        if(st!=LIE_OK)return st;
        st=lie_cuda_qwen4exp_hc_readout_act_kernel(a,e);
        return st==LIE_OK?lie_cuda_qwen4exp_hc_fused_up_mix(a,e):st;
    }
    st = lie_cuda_qwen4exp_hc_readout_normed_kernel(a, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_dense_mm_enqueue(&a->down, a->rows, 10240u,
        a->normed, a->down_logits, 1u, a->stream, e);
    if (st != LIE_OK) return st;
    if(a->has_inject) {
        st = lie_cuda_qwen4exp_dense_mm_enqueue(&a->inject_weight, a->rows, 10240u,
            a->normed, a->inject_logits, 1u, a->stream, e);
        if (st != LIE_OK) return st;
    }
    st = lie_cuda_qwen4exp_hc_readout_act_kernel(a, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_dense_mm_enqueue(&a->up, a->rows, 320u,
        a->activations, a->up_output, 0u, a->stream, e);
    if (st != LIE_OK) return st;
    (void)sizes;
    return lie_cuda_qwen4exp_hc_readout_mix_kernel(a, e);
}
