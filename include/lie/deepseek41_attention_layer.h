/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ATTENTION_LAYER_H
#define LIE_DEEPSEEK41_ATTENTION_LAYER_H
#include "lie/deepseek41_activation.h"
#include "lie/deepseek41_index_batch.h"
#include "lie/deepseek41_kv.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t layer, context, start, rows, heads;
    bool prefill;
} lie_deepseek41_attention_layer_request;

typedef struct {
    lie_deepseek41_kv_raw_buffers raw;
    lie_deepseek41_kv_publish_buffers publish;
    lie_deepseek41_index_select_buffers select;
    lie_deepseek41_device_span query, index_queries, index_weights, sinks, output, sorted;
} lie_deepseek41_attention_layer_buffers;

typedef struct {
    lie_deepseek41_attention_layer_plan layer;
    lie_deepseek41_rope_request query_rope, output_rope;
    lie_deepseek41_index_select_request index;
    lie_deepseek41_index_batch_buffers index_buffers;
    lie_deepseek41_attention_buffers attention_buffers;
} lie_deepseek41_attention_layer_binding;

/* Validate all active spans before the layer mutates them. Callers supply
 * the projected queries, raw KV, compressor inputs where applicable, and
 * the reusable index and attention scratch. A borrowing layer uses the
 * owner's compressed cache and the current batch's selected IDs. */
bool lie_deepseek41_attention_layer_bind(const lie_deepseek41_config *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_attention_layer_buffers *,
    lie_deepseek41_attention_layer_binding *out);

/* The projected queries and keys are transformed in place. Output has
 * passed BF16 rounding and inverse RoPE. The caller owns the context and
 * advances or retires its forward pass after stream completion. */
bool lie_hip_deepseek41_attention_layer(const lie_deepseek41_config *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_attention_layer_buffers *,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
