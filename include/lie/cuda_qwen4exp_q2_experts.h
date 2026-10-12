/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q2_EXPERTS_H
#define LIE_CUDA_QWEN4EXP_Q2_EXPERTS_H
#include "lie/cuda_experts.h"
#include "lie/cuda_qmm.h"
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI 5u
enum { LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA = 4u };
enum { LIE_CUDA_QWEN4EXP_DECODE_OUTPUT_ROWS_PER_WARP = 32u };
enum { LIE_CUDA_QWEN4EXP_PREFILL_OUTPUT_ROWS_PER_CTA = 64u };
/* Grouped default64-route prefill selects N128/eight warps for output width
 * >=128; explicit16-route and narrow output shapes retain N64/four warps.
 * Launch sizes report the selected grid; layouts/versions remain unchanged. */
enum { LIE_CUDA_QWEN4EXP_PREFILL_ROUTE_ROWS_PER_CTA = 16u };
enum { LIE_CUDA_QWEN4EXP_PREFILL_WIDE_ROUTE_ROWS_PER_CTA = 64u };
typedef enum {
    LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS = 16,
    LIE_CUDA_QWEN4EXP_EXPERT_Q2_K = 10
} lie_cuda_qwen4exp_expert_type;

/* Direct projection from the original GGUF expert bytes. Weights are laid
 * out [experts, output_rows, physical_input_columns], IDs are [rows, top_k],
 * BF16 activations are [rows, input_stride], and results are F32 or optional
 * BF16 [rows, top_k, output_rows]. Q2_K may have zero-padded physical input
 * columns; logical_k describes the activation width. All calls enqueue. */
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t rows, output_rows, physical_k, logical_k, input_stride;
    uint32_t experts, top_k, weight_type, shared_expert_id;
    /* Zero: x is [rows,K] and shared by all selected experts (gate/up).
     * One: x is [rows,top_k,K] and each route consumes its own row (down). */
    uint32_t input_per_route, output_bf16, grouped_prefill;
    void *stream;
    lie_cuda_span x, weights, expert_ids, output, status;
    /* Produced once by lie_cuda_experts_route_enqueue when grouped_prefill is set.
     * route_tile=0 uses the shared planner's64-route prefill policy;16 retains
     * the previous small item. Both use original-format register MMA. */
    lie_cuda_expert_plan route_plan;
} lie_cuda_qwen4exp_expert_args;
typedef struct {
    uint64_t input_bytes, weight_bytes, expert_id_bytes, output_bytes;
    /* Decode warp units cover32 output rows; prefill tiles cover64 or128.
     * grid_rows/grid_output describe route/column units. Decode flattens those
     * units over four independent warps per block, with a bounded stride loop. */
    uint32_t grid_rows, grid_output, grid_groups;
    lie_cuda_expert_plan_sizes route_plan;
} lie_cuda_qwen4exp_expert_sizes;

#define LIE_CUDA_QWEN4EXP_GATE_UP_ABI 3u
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t rows, output_rows, physical_k, input_stride;
    uint32_t experts, top_k, shared_expert_id, grouped_prefill;
    float swiglu_limit;
    void *stream;
    lie_cuda_span x, gate_weights, up_weights, expert_ids, output, status;
    lie_cuda_expert_plan route_plan;
} lie_cuda_qwen4exp_gate_up_args;
typedef struct {
    uint64_t input_bytes, gate_weight_bytes, up_weight_bytes;
    uint64_t expert_id_bytes, output_bytes;
    /* Decode uses32 columns per warp; grouped prefill retains64/128 tiles. */
    uint32_t grid_rows, grid_output, grid_groups;
    lie_cuda_expert_plan_sizes route_plan;
} lie_cuda_qwen4exp_gate_up_sizes;

/* status is cleared asynchronously on the supplied stream. When
 * shared_expert_id==experts, that final shared route is skipped and written
 * as zero; zero disables the sentinel. Any other ID outside [0, experts)
 * sets status[0], which the consumer must inspect before publishing output. */
lie_status lie_cuda_qwen4exp_expert_plan(
    const lie_cuda_qwen4exp_expert_args *, lie_cuda_qwen4exp_expert_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_expert_validate(
    const lie_cuda_qwen4exp_expert_args *, lie_cuda_qwen4exp_expert_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_expert_enqueue(
    const lie_cuda_qwen4exp_expert_args *, lie_error *);
/* Public model path: weight format and [K,N,E] geometry come from the
 * validated resident GGUF view, never from caller guesses. */
lie_status lie_cuda_qwen4exp_expert_enqueue_view(
    const lie_cuda_qwen4exp_tensor_view *,
    const lie_cuda_qwen4exp_expert_args *, lie_error *);
/* Continuation form for a composed routed projection: preserves the status
 * word cleared by the preceding gate/up stage and ORs down-projection faults
 * into it. The earlier clear and this call must share one ordered stream. */
lie_status lie_cuda_qwen4exp_expert_enqueue_view_sticky(
    const lie_cuda_qwen4exp_tensor_view *,
    const lie_cuda_qwen4exp_expert_args *, lie_error *);
/* Fused original-IQ2_XXS routed gate/up projection with the existing BF16
 * SwiGLU epilogue. The final shared-expert ID is emitted as zero so its dense
 * FFN can be evaluated independently and included by the caller. */
lie_status lie_cuda_qwen4exp_gate_up_plan(
    const lie_cuda_qwen4exp_gate_up_args *, lie_cuda_qwen4exp_gate_up_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_gate_up_validate(
    const lie_cuda_qwen4exp_gate_up_args *, lie_cuda_qwen4exp_gate_up_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *, lie_error *);
lie_status lie_cuda_qwen4exp_gate_up_enqueue_views(
    const lie_cuda_qwen4exp_tensor_view *, const lie_cuda_qwen4exp_tensor_view *,
    const lie_cuda_qwen4exp_gate_up_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
