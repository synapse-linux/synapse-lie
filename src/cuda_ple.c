/* SPDX-License-Identifier: MIT */
#include "cuda_ple_internal.h"
static lie_status enqueue(const lie_cuda_ple_args *a,int inplace,lie_error *e) {
    lie_status s=inplace?lie_cuda_ple_inplace_validate(a,e):lie_cuda_ple_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_embed(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&a->key,a->buffers[LIE_PLE_EMBED_STATUS],e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&a->value,a->buffers[LIE_PLE_EMBED_STATUS],e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_gate(a,e);if(s!=LIE_OK)return s;
    return lie_cuda_ple_conv(a,e);
}
lie_status lie_cuda_ple_prefix_enqueue(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) {
    lie_status s=lie_cuda_ple_prefix_validate(a,keep,out,e);if(s!=LIE_OK)return s;
    return lie_cuda_ple_prefix(a,keep,out,e);
}

lie_status lie_cuda_ple_enqueue(const lie_cuda_ple_args *a,lie_error *e) { return enqueue(a,0,e); }
lie_status lie_cuda_ple_inplace_enqueue(const lie_cuda_ple_args *a,lie_error *e) { return enqueue(a,1,e); }
lie_status lie_cuda_ple_inplace_prefix_enqueue(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) {
    lie_status s=lie_cuda_ple_inplace_prefix_validate(a,keep,out,e);if(s!=LIE_OK)return s;
    return lie_cuda_ple_prefix(a,keep,out,e);
}
