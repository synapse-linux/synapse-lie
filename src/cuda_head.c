/* SPDX-License-Identifier: MIT */
#include "cuda_head_internal.h"
lie_status lie_cuda_head_enqueue(const lie_cuda_head_args *a,lie_error *e) {
    lie_status s=lie_cuda_head_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_guard_enqueue(&a->mixer,a->upstream_status,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&a->projection,a->upstream_status,e);if(s!=LIE_OK)return s;
    return lie_cuda_head_check(a,e);
}
lie_status lie_cuda_head_prompt_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) {
    lie_status s=lie_cuda_head_prompt_validate(a,p,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_prompt_guard_enqueue(&a->mixer,p,a->upstream_status,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&a->projection,a->upstream_status,e);if(s!=LIE_OK)return s;
    return lie_cuda_head_check(a,e);
}
lie_status lie_cuda_head_readout_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) {
    lie_status s=lie_cuda_head_prompt_validate(a,p,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_prompt_guard_enqueue(&a->mixer,p,a->upstream_status,e);if(s!=LIE_OK)return s;
    /* The existing private checker uses projection.m/n to bound logits reads.
     * Zero that descriptor in a local copy so it checks only the HC candidate;
     * the borrowed caller's complete descriptor and logits stay untouched. */
    lie_cuda_head_args checked=*a;checked.projection=(lie_cuda_qmm_args){0};
    return lie_cuda_head_check(&checked,e);
}
