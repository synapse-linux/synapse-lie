/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_block.h"
#include "cuda_gdn_internal.h"
static lie_status enqueue(const lie_cuda_gdn_block_args *a,int summed,lie_cuda_span guard,lie_error *e) {
    lie_status s=guard.data?lie_cuda_gdn_block_guard_validate(a,guard,e):lie_cuda_gdn_block_validate(a,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(&a->gdn,e);if (s!=LIE_OK) return s;
    if(guard.data) {
        s=summed?lie_cuda_qmm_guarded_enqueue_summed(&a->input,guard,e):lie_cuda_qmm_guarded_enqueue(&a->input,guard,e);if(s!=LIE_OK)return s;
        s=lie_cuda_gdn_guard_enqueue(&a->gdn,guard,e);if(s!=LIE_OK)return s;
        return lie_cuda_qmm_guarded_enqueue_summed(&a->output,guard,e);
    }
    s=summed?lie_cuda_qmm_enqueue_summed(&a->input,e):lie_cuda_qmm_enqueue(&a->input,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_enqueue(&a->gdn,e);if(s!=LIE_OK)return s;return lie_cuda_qmm_enqueue_summed(&a->output,e);
}
lie_status lie_cuda_gdn_block_enqueue(const lie_cuda_gdn_block_args *a,lie_error *e) { return enqueue(a,0,(lie_cuda_span){0},e); }
lie_status lie_cuda_gdn_block_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_error *e) { return enqueue(a,1,(lie_cuda_span){0},e); }
lie_status lie_cuda_gdn_block_guard_enqueue(const lie_cuda_gdn_block_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_gdn_block_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,0,g,e):s;
}
lie_status lie_cuda_gdn_block_guard_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_gdn_block_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,1,g,e):s;
}
