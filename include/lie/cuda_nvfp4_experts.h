/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NVFP4_EXPERTS_H
#define LIE_CUDA_NVFP4_EXPERTS_H
#include "lie/cuda_experts.h"
#ifdef __cplusplus
extern "C" {
#endif
/* CUDA occupancy is prepared on the creator's device before capture. */
typedef struct {
    uint32_t abi_version,struct_bytes,blocks_gate,blocks_down_f32,blocks_down_bf16;
    int32_t device;
} lie_cuda_nvfp4_expert_launch;
/* The pinned NVFP4 expert kernel consumes the shared route plan. Gate/up has
 * BF16 X [rows,k], slots=plan.slots and BF16 output [pairs,n]; down has BF16
 * X [pairs,k], slots=0 and F32/BF16 output [pairs,n]. Packed weights are
 * [routed,n/32,k/32,M,144] U32 when skip is the last plan expert;
 * scale is [routed,M] F32. All spans are
 * borrowed GPU storage, retained through completion on plan.stream. */
typedef struct {
    lie_cuda_expert_plan plan;
    lie_cuda_nvfp4_expert_launch launch;
    uint32_t k,n,input_stride,epilogue;
    float limit;
    int32_t skip;
    lie_cuda_span x,weights,scale,output;
} lie_cuda_nvfp4_expert_args;
typedef struct {
    uint64_t input_bytes,weight_bytes,scale_bytes,output_bytes,max_units;
} lie_cuda_nvfp4_expert_sizes;
lie_status lie_cuda_nvfp4_expert_plan(const lie_cuda_nvfp4_expert_args *,lie_cuda_nvfp4_expert_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_expert_validate(const lie_cuda_nvfp4_expert_args *,lie_cuda_nvfp4_expert_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_expert_prepare(lie_cuda_nvfp4_expert_launch *,lie_error *);
lie_status lie_cuda_nvfp4_expert_enqueue(const lie_cuda_nvfp4_expert_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
