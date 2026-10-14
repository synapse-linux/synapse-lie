/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_ROUTER_H
#define LIE_CUDA_QWEN4EXP_ROUTER_H
#include "lie/cuda_qwen4exp_linear.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_ROUTER_ABI 3u
#define LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS 512u
#define LIE_CUDA_QWEN4EXP_ROUTER_TOP_K 10u
#define LIE_CUDA_QWEN4EXP_ROUTER_SLOTS 11u
typedef struct {
    uint32_t abi_version, struct_bytes, rows, hidden,mode;
    void *stream;
    lie_cuda_qwen4exp_tensor_view router, shared_router;
    lie_cuda_span x, router_logits, shared_logit, logits, expert_ids, weights;
    lie_cuda_span q8_partials;
} lie_cuda_qwen4exp_router_args;
typedef struct {
    uint64_t input_bytes, router_weight_bytes, shared_router_weight_bytes;
    uint64_t router_logits_bytes, shared_logit_bytes, logits_bytes;
    uint64_t expert_id_bytes, weights_bytes;
} lie_cuda_qwen4exp_router_sizes;
lie_status lie_cuda_qwen4exp_router_plan(
    const lie_cuda_qwen4exp_router_args *, lie_cuda_qwen4exp_router_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_router_validate(
    const lie_cuda_qwen4exp_router_args *, lie_cuda_qwen4exp_router_sizes *, lie_error *);
/* Enqueues Q8/BF16/F16/F32 router projections, packs the separate shared-router
 * scalar into the 513th logit, then reuses LIE's frozen deterministic top-k
 * selector. Output IDs/weights have eleven slots: ten routed experts plus the
 * separate shared expert at ID 512. */
lie_status lie_cuda_qwen4exp_router_enqueue(
    const lie_cuda_qwen4exp_router_args *, lie_error *);
lie_status lie_cuda_qwen4exp_router_pack_enqueue(
    lie_cuda_span router_logits, lie_cuda_span shared_logit,
    lie_cuda_span logits, uint32_t rows, void *stream, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
