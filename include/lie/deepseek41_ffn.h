/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_FFN_H
#define LIE_DEEPSEEK41_FFN_H
#include "lie/deepseek41_hc.h"
#include "lie/deepseek41_routed.h"
#include "lie/deepseek41_router.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    lie_deepseek41_hc_weight_view hc;
    lie_deepseek41_router_weight_view router;
    const lie_gguf_tensor_info *shared_gate, *shared_up, *shared_down;
} lie_deepseek41_ffn_weight_view;

typedef struct {
    lie_deepseek41_hc_prepare_buffers hc;
    /* collapsed is derived from hc.collapsed. */
    lie_deepseek41_router_buffers router;
    lie_deepseek41_device_span shared_gate, shared_up, shared_down;
    lie_deepseek41_device_span shared_gate_result, shared_up_result, shared_middle, shared_output;
    /* normalized and weights are derived from router.normalized and router.weights. */
    lie_deepseek41_routed_buffers routed;
    /* Zero selects the complete table. Otherwise sizes the scratch for
     * consecutive windows of at most this many individual expert routes. */
    uint32_t routed_capacity;
    lie_deepseek41_device_span output_residual;
} lie_deepseek41_ffn_buffers;

typedef struct {
    lie_deepseek41_hc_prepare_request prepare;
    lie_deepseek41_router_buffers router;
    lie_deepseek41_dense_request shared_pair, shared_down;
    lie_gpu_launch_grid shared_activation;
    lie_deepseek41_routed_buffers routed;
    lie_deepseek41_hc_expand_request expand;
    lie_deepseek41_hc_expand_buffers expansion;
} lie_deepseek41_ffn_binding;

bool lie_deepseek41_ffn_weights_view(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, lie_deepseek41_ffn_weight_view *);
bool lie_deepseek41_ffn_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *, lie_deepseek41_ffn_binding *);

/* Prepare consumes an attention residual and split. It produces the FFN
 * split, normalized activations and router outputs. It does not read
 * expert cache slots. The uploaded slot table may be populated later. */
bool lie_hip_deepseek41_ffn_prepare(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *, void *stream);
/* Independent from the routed loan. May run before the cache wait on the
 * same stream. A separate stream requires an explicit normalization fence. */
bool lie_hip_deepseek41_ffn_shared(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *, void *stream);
/* Enqueue a complete set of ready routes. Slot memory and its loan must
 * stay valid through retirement of this call. */
bool lie_hip_deepseek41_ffn_routed(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *, void *stream);
/* The cache supplies a compact, ordered table of count checked slots.
 * Submit gap-free windows on the same stream before expanding. */
bool lie_hip_deepseek41_ffn_routed_window(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *,
    uint32_t first, uint32_t count, void *stream);
/* Finish uses completed shared and routed outputs and retains the FFN split
 * for the next layer. The caller owns enqueue failure and retirement. */
bool lie_hip_deepseek41_ffn_expand(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_ffn_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
