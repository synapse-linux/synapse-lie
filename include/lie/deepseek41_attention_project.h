/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ATTENTION_PROJECT_H
#define LIE_DEEPSEEK41_ATTENTION_PROJECT_H
#include "lie/deepseek41_attention_layer.h"
#include "lie/deepseek41_dense.h"
#include "lie/deepseek41_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LIE_DEEPSEEK41_ATTN_NORM, LIE_DEEPSEEK41_ATTN_QUERY_A, LIE_DEEPSEEK41_ATTN_QUERY_NORM,
    LIE_DEEPSEEK41_ATTN_QUERY_B, LIE_DEEPSEEK41_ATTN_KV, LIE_DEEPSEEK41_ATTN_KV_NORM,
    LIE_DEEPSEEK41_ATTN_COMPRESSOR_KV, LIE_DEEPSEEK41_ATTN_COMPRESSOR_GATE,
    LIE_DEEPSEEK41_ATTN_COMPRESSOR_NORM, LIE_DEEPSEEK41_ATTN_INDEX_KEY,
    LIE_DEEPSEEK41_ATTN_INDEX_NORM, LIE_DEEPSEEK41_ATTN_INDEX_QUERY, LIE_DEEPSEEK41_ATTN_INDEX_WEIGHT,
    LIE_DEEPSEEK41_ATTN_SINKS, LIE_DEEPSEEK41_ATTN_OUTPUT_A, LIE_DEEPSEEK41_ATTN_OUTPUT_B,
    LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT
} lie_deepseek41_attention_weight;

typedef struct {
    const lie_gguf_tensor_info *tensor[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT];
    size_t index[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT];
} lie_deepseek41_attention_weight_view;

typedef struct {
    lie_deepseek41_device_span weight[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT];
    lie_deepseek41_device_span hidden, normalized, query_rank, low, output;
    /* Model weights inside this nested binding are supplied above:
     * the caller fills its activation, cache and scratch spans. */
    lie_deepseek41_attention_layer_buffers layer;
} lie_deepseek41_attention_project_buffers;

typedef struct {
    bool norm;
    union {
        lie_deepseek41_dense_request matrix;
        lie_deepseek41_rms_request rms;
    } request;
    lie_deepseek41_dense_buffers buffers;
} lie_deepseek41_attention_operator;

typedef struct {
    lie_deepseek41_attention_layer_buffers layer;
    lie_deepseek41_attention_operator before[10], after[2];
    uint32_t before_count;
} lie_deepseek41_attention_project_binding;

/* Resolve tensor identities and validate the original format and dimensions
 * before binding a resident upload. Null optional entries are inactive in
 * the layer's execution. Full-model head geometry is required. */
bool lie_deepseek41_attention_weights_view(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, lie_deepseek41_attention_weight_view *out);
bool lie_deepseek41_attention_project_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_attention_project_buffers *,
    lie_deepseek41_attention_project_binding *out);
bool lie_hip_deepseek41_attention_project(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_attention_project_buffers *,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
