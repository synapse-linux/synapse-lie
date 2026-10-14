/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q2_EXPERTS_H
#define LIE_CUDA_QWEN4EXP_Q2_EXPERTS_H
#include "lie/cuda_experts.h"
#include "lie/cuda_qmm.h"
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI 9u
#define LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI 3u
/* Actual linked CUDA implementation, for common-client execution metadata. */
uint32_t lie_cuda_qwen4exp_shared_q8_vector_enabled(void);
/* Prepared once by the current device/context owner before graph capture.
 * Each capacity belongs to its exact raw/packed and shared specialization. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint32_t iq2_blocks,q2_blocks,gate_up_blocks;
    uint32_t shared_q2_blocks,shared_gate_up_blocks;
    uint32_t packed_q2_blocks,packed_gate_up_blocks;
    uint32_t packed_shared_q2_blocks,packed_shared_gate_up_blocks;
    int32_t device;
} lie_cuda_qwen4exp_expert_launch;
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
    uint32_t input_per_route, output_bf16, grouped_prefill, grouped_decode;
    void *stream;
    lie_cuda_span x, weights, expert_ids, output, status;
    /* Produced once by lie_cuda_experts_route_enqueue. grouped_prefill uses
     * prefill=1 and route_tile=0 (64 routes) or16; grouped_decode uses
     * prefill=0/route_tile=0 (16 routes) and its prepared launch. They are
     * mutually exclusive and retain independent numerical phase policies. */
    lie_cuda_expert_plan route_plan;
    lie_cuda_qwen4exp_expert_launch decode_launch;
    /* Optional original Q8_0 [output_rows,logical_k] shared down matrix.
     * Consumes the shared route's own activation and writes its route slot.
     * Both fields zero retain the separate shared-expert path. */
    lie_cuda_span shared_weights;
    /* Optional SP02 lossless Q2_K down tile. Grouped prefill or SP06 decode
     * reads it. An empty original span requires this packed loan and a
     * supported packed launch; raw fallback then returns UNSUPPORTED. */
    lie_cuda_span packed_weights;
} lie_cuda_qwen4exp_expert_args;
typedef struct {
    uint64_t input_bytes, weight_bytes, expert_id_bytes, output_bytes;
    uint64_t shared_weight_bytes;
    uint64_t packed_weight_bytes;
    /* Decode warp units cover32 output rows; prefill tiles cover64 or128.
     * grid_rows/grid_output describe route/column units. Decode flattens those
     * units over four independent warps per block, with a bounded stride loop.
     * Grouped decode uses grid_groups (route items) instead of grid_rows. */
    uint32_t grid_rows, grid_output, grid_groups;
    lie_cuda_expert_plan_sizes route_plan;
} lie_cuda_qwen4exp_expert_sizes;

#define LIE_CUDA_QWEN4EXP_GATE_UP_ABI 8u
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t rows, output_rows, physical_k, input_stride;
    uint32_t experts, top_k, shared_expert_id, grouped_prefill, grouped_decode;
    float swiglu_limit;
    void *stream;
    lie_cuda_span x, gate_weights, up_weights, expert_ids, output, status;
    lie_cuda_expert_plan route_plan;
    lie_cuda_qwen4exp_expert_launch decode_launch;
    /* Either both original Q8_0 shared matrices, or both empty. */
    lie_cuda_span shared_gate_weights,shared_up_weights;
    /* Optional SP02 gate/up pair sidecar for grouped prefill or SP06 decode.
     * Empty original spans require this packed loan; raw fallback is then
     * unavailable. The caller must select packed consumers in both phases. */
    lie_cuda_span packed_gate_up;
    /* Explicit IQ2 pair pack kind; zero preserves the original SP02 layout. */
    uint32_t packed_gate_up_kind;
} lie_cuda_qwen4exp_gate_up_args;
typedef struct {
    uint64_t input_bytes, gate_weight_bytes, up_weight_bytes;
    uint64_t expert_id_bytes, output_bytes;
    uint64_t shared_gate_weight_bytes,shared_up_weight_bytes;
    uint64_t packed_gate_up_bytes;
    /* Decode uses32 columns per warp; grouped prefill retains64/128 tiles. */
    uint32_t grid_rows, grid_output, grid_groups;
    lie_cuda_expert_plan_sizes route_plan;
} lie_cuda_qwen4exp_gate_up_sizes;

/* No device query in validation. Prepare queries occupancy of the nine exact
 * IQ2/Q2 kernels once; NULL setup retains per-call queries. The descriptor owns
 * no allocation or registry and remains valid only in the owner's context. */
lie_status lie_cuda_qwen4exp_expert_launch_validate(
    const lie_cuda_qwen4exp_expert_launch *,lie_error *);
lie_status lie_cuda_qwen4exp_experts_prepare_shared(lie_kernel_setup *,
    lie_cuda_qwen4exp_expert_launch *,lie_error *);

/* status is cleared asynchronously on the supplied stream. Grouped decode
 * ORs a route-planner fault into status and suppresses all numerical writes. When
 * shared_expert_id==experts, that final route evaluates its optional Q8 matrix
 * or is written as zero when the shared loan is absent. Zero disables the
 * sentinel. Any other ID outside [0, experts)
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
 * SwiGLU epilogue. Optional Q8 shared gate/up matrices join the same route
 * launch and BF16 epilogue; absent loans preserve the separate dense FFN. */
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
