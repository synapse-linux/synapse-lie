/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_block.h"
#include "cuda_gdn_internal.h"
static lie_status enqueue(const lie_cuda_gdn_block_args *a,int summed,lie_error *e) {
    lie_status s=lie_cuda_gdn_block_validate(a,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(&a->gdn,e);if (s!=LIE_OK) return s;
    s=summed?lie_cuda_qmm_enqueue_summed(&a->input,e):lie_cuda_qmm_enqueue(&a->input,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_enqueue(&a->gdn,e);if (s!=LIE_OK) return s;
    return lie_cuda_qmm_enqueue_summed(&a->output,e);
}
lie_status lie_cuda_gdn_block_enqueue(const lie_cuda_gdn_block_args *a,lie_error *e) { return enqueue(a,0,e); }
lie_status lie_cuda_gdn_block_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_error *e) { return enqueue(a,1,e); }
