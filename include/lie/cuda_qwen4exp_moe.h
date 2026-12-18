/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_MOE_H
#define LIE_CUDA_QWEN4EXP_MOE_H
#include "lie/cuda_qwen4exp_router.h"
#include "lie/cuda_qwen4exp_q2_experts.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_MOE_ABI 12u
typedef struct {
    uint32_t abi_version, struct_bytes, rows, input_stride,mode;
    float swiglu_limit;
    void *stream;
    lie_cuda_qwen4exp_tensor_view router, shared_router;
    lie_cuda_qwen4exp_tensor_view gate_experts, up_experts, down_experts;
    lie_cuda_qwen4exp_tensor_view shared_gate, shared_up, shared_down;
    lie_cuda_span x;
    lie_cuda_span router_logits, shared_logit, logits, expert_ids, route_weights;
    lie_cuda_span routed_activations;
    lie_cuda_span shared_gate_logits, shared_up_logits, shared_activations;
    lie_cuda_span shared_down_output, expert_outputs, status;
    /* Private grouped route-map scratch. Supply capacities reported by the
     * planner for prefill or explicitly prepared grouped decode, including
     * single-row decode. Direct-route decode does not read these. */
    lie_cuda_span route_members, route_items, route_counts, route_rank, route_hist;
    lie_cuda_span q8_partials;
    /* Zero descriptor retains direct-route decode. A prepared descriptor
     * selects grouped16 decode only; prefill keeps its independent path. */
    lie_cuda_qwen4exp_expert_launch decode_launch;
    /* Phase-local candidate: Q8 shared gate/up/down join routed kernels.
     * Zero preserves the separately dispatched shared expert. */
    uint32_t shared_expert_fused;
    /* Optional SP03 resident IQ2 gate/up tile pair; prefill only. */
    lie_cuda_span packed_gate_up;
    /* Optional SP04 resident Q2_K down tile; prefill only. */
    lie_cuda_span packed_down;
    uint32_t packed_gate_up_kind;
    /* One-based layer in the admitted fixed2048 Q8 gate/up policy. The
     * joined FP32 logits use shared_gate_logits; shared_up_logits is empty. */
    uint32_t shared_pair_layer;
} lie_cuda_qwen4exp_moe_args;

typedef struct {
    uint64_t input_bytes;
    uint64_t packed_gate_up_bytes;
    uint64_t router_weight_bytes, shared_router_weight_bytes;
    uint64_t gate_weight_bytes, up_weight_bytes, down_weight_bytes;
    uint64_t shared_gate_weight_bytes, shared_up_weight_bytes, shared_down_weight_bytes;
    uint64_t router_logits_bytes, shared_logit_bytes, logits_bytes;
    uint64_t expert_id_bytes, route_weight_bytes, routed_activation_bytes;
    uint64_t shared_gate_logits_bytes, shared_up_logits_bytes, shared_activation_bytes;
    uint64_t shared_down_bytes, expert_output_bytes, status_bytes;
    lie_cuda_expert_plan_sizes route_plan;
} lie_cuda_qwen4exp_moe_sizes;

/* Plans and executes the Qwen4Exp feed-forward MoE branch on one caller-owned
 * stream. Router and shared dense matrices retain their original supported
 * GGUF encoding (Q8_0/F32/F16/BF16); routed gate/up use original IQ2_XXS and
 * routed down uses original Q2_K. Original Q4_K gate/up and MXFP4 down
 * use F32 routers and a separate Q8_0 shared expert. Q4 decode uses direct
 * routing. Q4 prefill may admit grouped routes at qualified shapes.
 * Both routed profiles use BF16 inputs and preserve the source encodings.
 * All buffers are
 * caller-owned, no allocation or synchronization occurs, and every loan must
 * remain alive through stream completion. `expert_outputs` and shared down
 * are F32 for DECODE and BF16 for PREFILL, [rows,11,2560], including the separate shared expert in slot 10;
 * `route_weights` and packed `logits` remain available for the following
 * hyper-connection grouped write-back. Inspect status before publishing
 * outputs; a nonzero value invalidates them. Grouped calls also require the
 * route-map scratch capacities reported by the planner. */
lie_status lie_cuda_qwen4exp_moe_plan(
    const lie_cuda_qwen4exp_moe_args *, lie_cuda_qwen4exp_moe_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_moe_validate(
    const lie_cuda_qwen4exp_moe_args *, lie_cuda_qwen4exp_moe_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_moe_enqueue(
    const lie_cuda_qwen4exp_moe_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
