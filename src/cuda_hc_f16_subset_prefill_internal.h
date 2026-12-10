/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_F16_SUBSET_PREFILL_INTERNAL_H
#define LIE_CUDA_HC_F16_SUBSET_PREFILL_INTERNAL_H
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#define LIE_HC_F16_SUBSET_SHARED_BYTES 49152u
static inline int lie_hc_f16_subset_prefill_shape(
    const lie_cuda_qwen4exp_scalar_mm_args *a,
    const lie_cuda_qwen4exp_scalar_mm_sizes *z) {
    return a&&z&&a->m==2048u&&a->n==320u&&a->k==10240u&&
        a->input_stride==10240u&&a->weight_type==LIE_GGUF_F16&&
        a->output_f32==1u&&z->split_k==2u&&a->x.data&&a->weights.data&&
        !((uintptr_t)a->x.data&15u)&&!((uintptr_t)a->weights.data&15u);
}
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical entry. The C17 caller must first bind the original view
 * to its completed weight-owner certificate. Synthetic GPU qualification uses
 * independently inspected operands. This entry performs no model retyping. */
lie_status lie_cuda_hc_f16_subset_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
lie_status lie_cuda_hc_f16_subset_prefill_prepare(lie_error *);
/* Two ten-word rows: registers/static/dynamic/local/driver CTA cap,
 * SM count/shared per SM/registers per SM/threads per SM/threads per CTA. */
lie_status lie_cuda_hc_f16_subset_prefill_info(uint32_t *,uint32_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
