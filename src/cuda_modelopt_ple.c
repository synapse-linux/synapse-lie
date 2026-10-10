/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::ple_block, ModelOpt BF16 route.
 * GPU arithmetic is supplied by the pinned PLE and BF16 numerical kernels. */
#include "lie/cuda_modelopt_ple.h"
#include "cuda_ple_internal.h"
lie_status lie_cuda_modelopt_ple_enqueue(const lie_cuda_modelopt_ple_args *a,lie_error *e) {
    lie_cuda_modelopt_ple_sizes sizes;
    lie_status s=lie_cuda_modelopt_ple_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_embed(&a->ple,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_bf16_mm_enqueue(&a->key,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_bf16_mm_enqueue(&a->value,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_gate(&a->ple,e);if(s!=LIE_OK)return s;
    return lie_cuda_ple_conv(&a->ple,e);
}
