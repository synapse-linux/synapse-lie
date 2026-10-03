/* SPDX-License-Identifier: MIT */
#include "cuda_hc_internal.h"
lie_status lie_cuda_hc_enqueue(const lie_cuda_hc_args *a,lie_error *e) {
    lie_cuda_hc_sizes sizes;lie_status s=lie_cuda_hc_validate(a,&sizes,e);if (s!=LIE_OK) return s;
    if (lie_cuda_hc_fused_eligible(a,&sizes)) {
        s=lie_cuda_hc_norm_down(a,sizes.down_parts,e);if (s!=LIE_OK) return s;
        s=lie_cuda_hc_act(a,sizes.down_parts,e);return s==LIE_OK?lie_cuda_hc_up_mix(a,e):s;
    }
    lie_cuda_qmm_args down,up;lie_cuda_hc_projections(a,&down,&up);
    s=lie_cuda_hc_norm(a,e);if (s!=LIE_OK) return s;
    s=a->prefill?lie_cuda_qmm_enqueue_summed(&down,e):lie_cuda_qmm_partials_enqueue(&down,sizes.down_parts,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_act(a,sizes.down_parts,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qmm_enqueue_summed(&up,e);return s==LIE_OK?lie_cuda_hc_mix(a,e):s;
}

lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status s=lie_cuda_hc_guard_validate(a,guard,e);if (s!=LIE_OK) return s;
    lie_cuda_hc_sizes sizes;lie_cuda_hc_layout(a,&sizes,e);lie_cuda_qmm_args down,up;lie_cuda_hc_projections(a,&down,&up);
    if (lie_cuda_hc_fused_eligible(a,&sizes)) {
        s=lie_cuda_hc_norm_down_guard(a,sizes.down_parts,guard,e);if (s!=LIE_OK) return s;
        s=lie_cuda_hc_act_guard(a,sizes.down_parts,guard,e);return s==LIE_OK?lie_cuda_hc_up_mix_guard(a,guard,e):s;
    }
    s=lie_cuda_hc_norm_guard(a,guard,e);if (s!=LIE_OK) return s;
    s=a->prefill?lie_cuda_qmm_guarded_enqueue_summed(&down,guard,e):lie_cuda_qmm_partials_guard_enqueue(&down,sizes.down_parts,guard,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_act_guard(a,sizes.down_parts,guard,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&up,guard,e);return s==LIE_OK?lie_cuda_hc_mix_guard(a,guard,e):s;
}
