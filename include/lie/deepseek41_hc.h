/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_HC_H
#define LIE_DEEPSEEK41_HC_H
#include "lie/deepseek41_dense.h"
#include "lie/deepseek41_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LIE_DEEPSEEK41_HC_INITIAL,
    LIE_DEEPSEEK41_HC_PRE_ONLY,
    LIE_DEEPSEEK41_HC_SPLIT
} lie_deepseek41_hc_previous;

typedef struct {
    const lie_gguf_tensor_info *projection, *scales, *bias;
} lie_deepseek41_hc_weight_view;

typedef struct {
    lie_deepseek41_device_span projection, scales, bias;
} lie_deepseek41_hc_weights;

typedef struct {
    uint32_t rows;
    lie_deepseek41_hc_previous previous;
} lie_deepseek41_hc_prepare_request;

typedef struct {
    lie_deepseek41_device_span residual, prior, collapsed;
} lie_deepseek41_hc_collapse_buffers;

typedef struct {
    uint32_t prior_stride;
    lie_gpu_launch_grid grid;
} lie_deepseek41_hc_collapse_plan;

typedef struct {
    lie_deepseek41_device_span residual, prior, flat_norm, mix, split, collapsed;
    lie_deepseek41_hc_weights weights;
} lie_deepseek41_hc_prepare_buffers;

typedef struct {
    size_t residual_bytes, flat_bytes, split_bytes, previous_bytes;
    uint32_t previous_stride;
    lie_gpu_launch_grid split, collapse;
} lie_deepseek41_hc_prepare_plan;

typedef struct {
    uint32_t rows;
    bool add, round_sum;
} lie_deepseek41_hc_expand_request;

typedef struct {
    lie_deepseek41_device_span residual, split, block, add, output;
} lie_deepseek41_hc_expand_buffers;

bool lie_deepseek41_hc_weights_view(const lie_deepseek41_gguf_catalog *, uint32_t layer,
    bool feedforward, lie_deepseek41_hc_weight_view *);
bool lie_deepseek41_hc_prepare_bind(const lie_deepseek41_hc_prepare_request *,
    const lie_deepseek41_hc_prepare_buffers *, lie_deepseek41_hc_prepare_plan *);
bool lie_deepseek41_hc_expand_bind(const lie_deepseek41_hc_expand_request *,
    const lie_deepseek41_hc_expand_buffers *, lie_gpu_launch_grid *);
bool lie_deepseek41_hc_collapse_bind(const lie_deepseek41_hc_prepare_request *,
    const lie_deepseek41_hc_collapse_buffers *, lie_deepseek41_hc_collapse_plan *);
bool lie_hip_deepseek41_hc_collapse(const lie_deepseek41_hc_prepare_request *,
    const lie_deepseek41_hc_collapse_buffers *, void *stream);

/* The new split is written for expansion and the next sublayer. The
 * collapsed BF16 result consumes the prior split's pre coefficients.
 * INITIAL is equivalent to the model's initial [1, 0, 0, 0] coefficients. */
bool lie_hip_deepseek41_hc_prepare(const lie_deepseek41_hc_prepare_request *,
    const lie_deepseek41_hc_prepare_buffers *, void *stream);
/* round_sum selects the BF16 boundary after adding shared + routed output.
 * The ROCm V4.1 fallback uses it in both decode and prefill. */
bool lie_hip_deepseek41_hc_expand(const lie_deepseek41_hc_expand_request *,
    const lie_deepseek41_hc_expand_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
