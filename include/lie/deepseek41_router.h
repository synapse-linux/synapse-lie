/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ROUTER_H
#define LIE_DEEPSEEK41_ROUTER_H
#include "lie/deepseek41_dense.h"
#include "lie/deepseek41_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t layer, rows;
    bool visual_bias;
} lie_deepseek41_router_request;

typedef struct {
    const lie_gguf_tensor_info *norm, *gate, *bias;
} lie_deepseek41_router_weight_view;

typedef struct {
    lie_deepseek41_device_span collapsed, norm_weight, gate, bias;
    lie_deepseek41_device_span normalized, logits, selected, weights;
} lie_deepseek41_router_buffers;

typedef struct {
    lie_deepseek41_rms_request normalize;
    lie_deepseek41_dense_request project;
    lie_gpu_launch_grid select;
} lie_deepseek41_router_plan;

/* All rows use the same text or visual bias. Mixed batches use distinct
 * views for contiguous runs of rows sharing a bias. Selected IDs and
 * weights are token-major [rows][6] in descending biased score order. */
bool lie_deepseek41_router_weights_view(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, lie_deepseek41_router_weight_view *);
bool lie_deepseek41_router_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_router_buffers *,
    lie_deepseek41_router_plan *);
bool lie_hip_deepseek41_router(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_router_request *, const lie_deepseek41_router_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
