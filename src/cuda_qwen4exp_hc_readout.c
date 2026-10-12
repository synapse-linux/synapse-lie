/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"

static lie_status enqueue(const lie_cuda_qwen4exp_hc_readout_args *a,
    uint32_t normalized,lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_hc_readout_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    /* Q8_0 decode and short-row projections use the Spark-derived Tensor Core
     * matmul path below. The older scalar fusion remains callable by its
     * isolated numerical fixture, but it must not bypass the accelerated
     * Q8_0 operator in the model runtime. */
    if(!normalized) {
        st = lie_cuda_qwen4exp_hc_readout_normed_kernel(a, e);
        if (st != LIE_OK) return st;
    }
    st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->down, a->rows, 10240u,
        a->normed, a->down_logits, 1u, a->stream,a->q8_partials,a->mode,e);
    if (st != LIE_OK) return st;
    if(a->has_inject) {
        st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->inject_weight,
            a->rows,10240u,a->normed,a->inject_logits,1u,a->stream,
            a->q8_partials,a->mode,e);
        if (st != LIE_OK) return st;
    }
    st = lie_cuda_qwen4exp_hc_readout_act_kernel(a, e);
    if (st != LIE_OK) return st;
    if (lie_cuda_qwen4exp_hc_readout_upmix_eligible(a))
        return a->up.type==LIE_GGUF_F16?
            lie_cuda_qwen4exp_hc_f16_upmix_kernel(a,e):
            lie_cuda_qwen4exp_hc_q8_upmix_kernel(a,e);
    st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->up,a->rows,320u,
        a->activations,a->up_output,0u,a->stream,a->q8_partials,a->mode,e);
    if (st != LIE_OK) return st;
    (void)sizes;
    return lie_cuda_qwen4exp_hc_readout_mix_kernel(a, e);
}

lie_status lie_cuda_qwen4exp_hc_readout_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    return enqueue(a,0u,e);
}
lie_status lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a, lie_error *e) {
    return enqueue(a,1u,e);
}
