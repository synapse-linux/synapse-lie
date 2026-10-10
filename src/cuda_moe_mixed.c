/* SPDX-License-Identifier: MIT */
#include "cuda_moe_mixed_internal.h"
#include "lie/cuda_copy.h"
lie_status lie_cuda_moe_mixed_enqueue(const lie_cuda_moe_mixed_args *a,lie_cuda_moe_mixed_result *out,lie_error *e) {
    lie_status r=lie_cuda_moe_mixed_validate(a,out,e);if(r!=LIE_OK)return r;
    lie_cuda_moe_mixed_result result;lie_cuda_span target;
    r=lie_cuda_moe_mixed_build(a,&result,&target,e);if(r!=LIE_OK)return r;
    r=lie_cuda_copy_guard_enqueue(a->decode_input,target,target.bytes,a->guard,a->joined->plan.stream,e);if(r!=LIE_OK)return r;
    r=lie_cuda_moe_pairs_guard_enqueue(a->joined,a->guard,e);if(r!=LIE_OK)return r;
    *out=result;return LIE_OK;
}
