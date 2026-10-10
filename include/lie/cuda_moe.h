/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MOE_H
#define LIE_CUDA_MOE_H
#include "lie/cuda_experts.h"
#include "lie/kernel_setup.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MOE_ABI 1u
/* plan.experts includes the shared expert last; plan.slots = top_k + 1.
 * Router rows are BF16 [experts,dims]. Picks/weights/logits and every other
 * span are caller-owned. Gate/up and down use the expert4 layout. */
typedef struct {
    uint32_t abi_version,struct_bytes,dims,width,input_stride;
    float limit;
    lie_cuda_expert_plan plan;
    lie_cuda_expert_launch launch;
    lie_cuda_span x,router,gate_up,down,logits,weights,act,pair_output,output;
    /* Optional creator-owned loan, retained with the CUDA memory parent and
     * numerical module through completion. NULL keeps per-call setup. */
    lie_kernel_setup *kernel_setup;
} lie_cuda_moe_args;
typedef struct {
    lie_cuda_expert_plan_sizes plan;
    uint64_t x,router,gate_up,down,logits,weights,act,pair_output,output;
} lie_cuda_moe_sizes;
lie_status lie_cuda_moe_layout(const lie_cuda_moe_args *,lie_cuda_moe_sizes *,lie_error *);
lie_status lie_cuda_moe_validate(const lie_cuda_moe_args *,lie_cuda_moe_sizes *,lie_error *);
/* C17 orchestration of router -> stable top-k -> grouping -> gate/up -> down
 * -> ordered combination. Enqueue only, no allocation or synchronization.
 * Nonfinite router logits invalidate the device plan and suppress all final
 * output. Inspect counts[2] AFTER completion, before publishing output.
 * Every buffer stays pinned through completion even after partial failure. */
lie_status lie_cuda_moe_enqueue(const lie_cuda_moe_args *,lie_error *);
/* Deferred-combination variant for HC consumers. output must be zero; the
 * caller consumes pair_output/weights only behind the completed plan fault
 * guard. All other shapes, arithmetic, lifetime and validation rules remain. */
lie_status lie_cuda_moe_pairs_layout(const lie_cuda_moe_args *,lie_cuda_moe_sizes *,lie_error *);
lie_status lie_cuda_moe_pairs_validate(const lie_cuda_moe_args *,lie_cuda_moe_sizes *,lie_error *);
lie_status lie_cuda_moe_pairs_enqueue(const lie_cuda_moe_args *,lie_error *);
/* Immutable, aligned4/disjoint device U32 guard. Nonzero skips router reads,
 * writes invalid picks/zero weights, and propagates plan.counts[2]!=0 before
 * expert kernels. Logits/activations/pair outputs remain untouched. */
lie_status lie_cuda_moe_pairs_guard_validate(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
