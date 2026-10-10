/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NVFP4_MOE_H
#define LIE_CUDA_NVFP4_MOE_H
#include "lie/cuda_moe.h"
#include "lie/cuda_nvfp4_experts.h"
#include "lie/cuda_nvfp4_shared.h"
#include "lie/cuda_modelopt_face.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Original nvfp4_moe.moe stage order. Each operand is an explicit borrowed
 * GPU loan; the route plan includes one shared expert last, and its prefill
 * tile is 16. The caller supplies contiguous shared temporaries and split-K
 * partials. This writes pair_output and weights for the downstream HC step;
 * it does not combine them or publish results. The plan's device fault flag
 * must be checked after stream completion. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_moe_args route;
    lie_cuda_nvfp4_expert_args routed_gate_up,routed_down;
    lie_cuda_nvfp4_shared_args shared_gate_up,shared_down;
    lie_cuda_nvfp4_shared_act_args shared_activation;
    lie_cuda_nvfp4_slot_copy_args copy_activation,copy_down;
} lie_cuda_nvfp4_moe_args;
lie_status lie_cuda_nvfp4_moe_pairs_validate(const lie_cuda_nvfp4_moe_args *,lie_error *);
lie_status lie_cuda_nvfp4_moe_pairs_enqueue(const lie_cuda_nvfp4_moe_args *,lie_error *);
/* Same original MoE stage order when shared gate/up and down are ModelOpt
 * MXFP8 or mixed block-FP8/BF16 faces. The face output is BF16; the decode
 * down assignment casts it into the F32 pair buffer, as Tensor.copy_ does.
 * Routed experts, activation and plan are identical to the plain branch. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_moe_args route;
    lie_cuda_nvfp4_expert_args routed_gate_up,routed_down;
    lie_cuda_modelopt_face_args shared_gate_up,shared_down;
    lie_cuda_nvfp4_shared_act_args shared_activation;
    lie_cuda_nvfp4_slot_copy_args copy_activation,copy_down_prompt;
    lie_cuda_nvfp4_slot_bf16_f32_args copy_down_decode;
} lie_cuda_nvfp4_face_moe_args;
lie_status lie_cuda_nvfp4_face_moe_pairs_validate(const lie_cuda_nvfp4_face_moe_args *,lie_error *);
lie_status lie_cuda_nvfp4_face_moe_pairs_enqueue(const lie_cuda_nvfp4_face_moe_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
