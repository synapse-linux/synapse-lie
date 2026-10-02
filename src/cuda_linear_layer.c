/* SPDX-License-Identifier: MIT */
#include "cuda_linear_internal.h"
#include "cuda_gdn_internal.h"
lie_status lie_cuda_linear_layer_enqueue(const lie_cuda_linear_layer_args *a,lie_error *e) {
    lie_status s=lie_cuda_linear_layer_validate(a,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(&a->gdn.gdn,e);if (s!=LIE_OK) return s;
    lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);
    s=lie_cuda_hc_writeback_enqueue(&w[0],e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_enqueue(&a->attention_hc,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_block_enqueue_summed(&a->gdn,e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_writeback_enqueue(&w[1],e);if (s!=LIE_OK) return s;
    s=lie_cuda_hc_enqueue(&a->mlp_hc,e);if (s!=LIE_OK) return s;
    s=lie_cuda_moe_pairs_enqueue(&a->moe,e);if (s!=LIE_OK) return s;
    lie_cuda_span fault={(char*)a->moe.plan.counts.data+8,4};
    s=lie_cuda_hc_writeback_guard_enqueue(&w[2],fault,e);if (s!=LIE_OK) return s;
    return lie_cuda_linear_check(a,e);
}
