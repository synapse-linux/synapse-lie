/* SPDX-License-Identifier: MIT */
#include "cuda_hc_internal.h"
lie_status lie_cuda_hc_enqueue(const lie_cuda_hc_args *a,lie_error *e) {
    lie_cuda_hc_sizes sizes;lie_status s=lie_cuda_hc_validate(a,&sizes,e);if (s!=LIE_OK) return s;
    lie_cuda_qmm_args down,up;lie_cuda_hc_projections(a,&down,&up);
    s=lie_cuda_hc_norm(a,e);if (s!=LIE_OK) return s;
    s=a->prefill?lie_cuda_qmm_enqueue_summed(&down,e):lie_cuda_qmm_partials_enqueue(&down,sizes.down_parts,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_act(a,sizes.down_parts,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qmm_enqueue_summed(&up,e);return s==LIE_OK?lie_cuda_hc_mix(a,e):s;
}
