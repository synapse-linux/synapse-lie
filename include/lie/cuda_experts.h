/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_EXPERTS_H
#define LIE_CUDA_EXPERTS_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_EXPERT_ABI 1u
enum { LIE_CUDA_EXPERT_Q4_ROUTE_TILE = 16u, LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE = 4u };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,slots,experts,prefill;
    void *stream;
    lie_cuda_span picks,members,items,counts,rank,hist;
    /* Zero keeps the original grouped prefill tile (64). NVFP4 uses 16.
     * The compact four-route tile is for original Q4 prefill consumers. */
    uint32_t route_tile;
} lie_cuda_expert_plan;
typedef struct {
    uint32_t pairs,max_items,tile;
    uint64_t picks_bytes,members_bytes,items_bytes,counts_bytes,rank_bytes,hist_bytes;
} lie_cuda_expert_plan_sizes;
/* Prepared by the sole current-device owner before graph capture. Remains
 * valid only for that CUDA device/context. No allocation or device reset. */
typedef struct {
    uint32_t abi_version,struct_bytes,decode_blocks_f32,decode_blocks_gate;
    int32_t device;
} lie_cuda_expert_launch;
typedef struct {
    lie_cuda_expert_plan plan;
    lie_cuda_expert_launch launch;
    uint32_t k,n,input_stride,epilogue; /* 0 FP32 down, 2 BF16 SwiGLU, 3 BF16 PP down */
    float limit; /* finite >=0; SwiGLU clip, zero means disabled */
    lie_cuda_span x,weights,output;
} lie_cuda_expert_args;
typedef struct { uint64_t input_bytes,weight_bytes,output_bytes; } lie_cuda_expert_sizes;
lie_status lie_cuda_expert_plan_layout(const lie_cuda_expert_plan *,lie_cuda_expert_plan_sizes *,lie_error *);
lie_status lie_cuda_expert_plan_validate(const lie_cuda_expert_plan *,lie_cuda_expert_plan_sizes *,lie_error *);
lie_status lie_cuda_expert_validate(const lie_cuda_expert_args *,lie_cuda_expert_sizes *,lie_error *);
lie_status lie_cuda_experts_prepare(lie_cuda_expert_launch *,lie_error *);
/* Same prepared descriptor, with shared once-per-symbol prefill setup and
 * decode launch-capacity queries. The parent lends its registry only for this
 * call; NULL retains legacy per-call queries/setup. No registry or numerical
 * module owner is added. */
lie_status lie_cuda_experts_prepare_shared(lie_kernel_setup *,lie_cuda_expert_launch *,lie_error *);
/* All calls enqueue only; retain buffers until stream/event completion even
 * after failure. Route once, then reuse the plan for gate/up and down on the
 * same stream. counts[2] is a device fault flag: nonzero means invalid picks,
 * no valid numerical output. The owner must check it before publishing results.
 * members/items/counts/rank/hist are private scratch, never external plans. */
lie_status lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *,lie_error *);
lie_status lie_cuda_experts_enqueue(const lie_cuda_expert_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
