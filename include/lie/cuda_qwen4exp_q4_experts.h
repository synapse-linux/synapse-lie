/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q4_EXPERTS_H
#define LIE_CUDA_QWEN4EXP_Q4_EXPERTS_H
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI 1u
enum { LIE_Q4_EXPERT_ID = 1u, LIE_Q4_EXPERT_NUMERIC = 2u, LIE_Q4_EXPERT_UPSTREAM = 4u };
typedef struct {
    uint32_t abi_version, struct_bytes, rows, input_stride, output_f32;
    float swiglu_limit;
    void *stream;
    lie_cuda_qwen4exp_tensor_view gate, up, down;
    lie_cuda_span x, expert_ids, activations, output, status, upstream_status;
} lie_cuda_qwen4exp_q4_experts_args;
typedef struct {
    uint64_t input_bytes, gate_bytes, up_bytes, down_bytes, id_bytes;
    uint64_t activation_bytes, output_bytes, status_bytes;
    uint32_t gate_blocks, down_blocks, slots;
} lie_cuda_qwen4exp_q4_experts_sizes;
/* Original Qwen4Exp routed expert profile: Q4_K [2560,640,512] gate/up and MXFP4
 * [640,2560,512] down. Inputs/activations are BF16; down is explicit F32 or
 * BF16. IDs [rows,11] select 0..511; 512 writes zero, for separately computed
 * shared-expert output. Other IDs set status without accessing weight memory.
 * No padding to 768, packing, requantization or decoded weight allocation.
 * Both weight decoders retain original F32 values, including GGML's E8M0-half
 * edge cases and positive zero for both MXFP4 zero codes. Gate/up uses the
 * existing BF16/clipping/SwiGLU boundaries. The final MoE route weighting and
 * hyper-connection update are separate existing operators.
 * Plans validate atomically; enqueue validates the entire chain
 * before clearing status and submitting gate/up then sticky down on one queue.
 * Rows 1..2048, no runtime allocation, host wait, state update or CPU forward.
 * A nonzero upstream guard suppresses all writes except status. Scratch and
 * outputs are unusable until completed status0. Retain every loan and owner
 * through completion/drain, also after partial submission or cancellation. */
lie_status lie_cuda_qwen4exp_q4_experts_plan(const lie_cuda_qwen4exp_q4_experts_args *,
    lie_cuda_qwen4exp_q4_experts_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_q4_experts_validate(const lie_cuda_qwen4exp_q4_experts_args *,
    lie_cuda_qwen4exp_q4_experts_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_q4_experts_enqueue(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
