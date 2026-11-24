/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_TOKEN_IO_H
#define LIE_DEEPSEEK41_TOKEN_IO_H
#include "lie/deepseek41_hc.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const lie_gguf_tensor_info *embedding, *norm, *head;
} lie_deepseek41_token_weight_view;

bool lie_deepseek41_token_weights_view(const lie_deepseek41_gguf_catalog *, lie_deepseek41_token_weight_view *);

typedef struct {
    uint32_t rows;
    bool visual;
} lie_deepseek41_embed_request;

typedef struct {
    lie_deepseek41_device_span tokens, embedding, visual_rows, residual;
} lie_deepseek41_embed_buffers;

/* Text uses physical int32 token IDs and the resident F16 GGUF matrix.
 * A visual span supplies preprojected F32 rows in place of token IDs.
 * Each embedding is copied into all four residual channels. Mixed
 * input submits contiguous text and visual spans separately. */
bool lie_deepseek41_embed_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_embed_request *, const lie_deepseek41_embed_buffers *, lie_gpu_launch_grid *);
bool lie_hip_deepseek41_embed(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_embed_request *, const lie_deepseek41_embed_buffers *, void *stream);

typedef struct {
    uint32_t rows;
    /* PRE_ONLY uses four packed coefficients per row; SPLIT borrows
     * the full final FFN split with a stride of 24. */
    lie_deepseek41_hc_previous pre;
} lie_deepseek41_readout_request;

typedef struct {
    lie_deepseek41_hc_collapse_buffers hc;
    lie_deepseek41_device_span norm, head, normalized, logits;
} lie_deepseek41_readout_buffers;

typedef struct {
    lie_deepseek41_hc_prepare_request collapse;
    lie_deepseek41_rms_request normalize;
    lie_deepseek41_dense_request project;
} lie_deepseek41_readout_plan;

/* Takes rows already selected by the caller and writes token-major F32
 * logits in vocabulary order. Collapse and RMS retain their BF16 boundaries.
 * The head has no BF16 rounding of its output. */
bool lie_deepseek41_readout_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_readout_request *, const lie_deepseek41_readout_buffers *, lie_deepseek41_readout_plan *);
bool lie_hip_deepseek41_readout(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_readout_request *, const lie_deepseek41_readout_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
