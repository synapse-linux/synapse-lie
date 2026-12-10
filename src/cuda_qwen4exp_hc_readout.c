/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#ifdef LIE_SPARK_F16_HC_COMPLETE
#include "cuda_spark_hc_complete.h"
#endif

static lie_status enqueue(const lie_cuda_qwen4exp_hc_readout_args *a,
    uint32_t normalized,lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_args selected;
    if(a){selected=lie_cuda_qwen4exp_hc_readout_resolve(*a);a=&selected;}
    lie_cuda_qwen4exp_hc_readout_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_hc_readout_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    /* Down/inject use the common dense owner. The selected DS4 up/mix below
     * is decode-only for the admitted 1..8 request slots. Each token owns a
     * donor grid.y row; prompt windows retain the independent prefill path. */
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
    if (lie_cuda_qwen4exp_hc_readout_upmix_eligible(a)) {
        if (a->mode == LIE_CUDA_QMM_DECODE && a->rows <= 8u)
            return lie_cuda_qwen4exp_hc_ds4_upmix_kernel(a,e);
#ifdef LIE_DS4_NATIVE_PREFILL_CANDIDATE
#ifdef LIE_SPARK_F16_HC_COMPLETE
        if(lie_cuda_hc_complete_eligible(a)) {
            st=lie_cuda_hc_complete_enqueue_validated(a,e);
            if(st==LIE_OK) {
                const uint32_t key[10]={LIE_CUDA_QMM_PREFILL,LIE_GGUF_F16,
                    LIE_SPARK_HC_COMPLETE_ROWS,10240u,320u,LIE_Q4_PATH_HC_COMPLETE_PREFILL,0u,64u,1u,0u};
                lie_qwen4exp_profile_record(a->up.profile,key);
            }
            return st;
        }
#endif
        if(a->mode==LIE_CUDA_QMM_PREFILL&&a->up.type==LIE_GGUF_F16)
            return lie_cuda_qwen4exp_hc_ds4_prefill_kernel(a,e);
#endif
        return a->up.type==LIE_GGUF_F16?
            lie_cuda_qwen4exp_hc_f16_upmix_kernel(a,e):
            lie_cuda_qwen4exp_hc_q8_upmix_kernel(a,e);
    }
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
