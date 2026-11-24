/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_HC_ATTENTION_H
#define LIE_DEEPSEEK41_HC_ATTENTION_H
#include "lie/deepseek41_attention_project.h"
#include "lie/deepseek41_hc.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    lie_deepseek41_hc_prepare_buffers hc;
    /* hidden is derived from hc.collapsed. */
    lie_deepseek41_attention_project_buffers attention;
    lie_deepseek41_device_span output_residual;
} lie_deepseek41_hc_attention_buffers;

typedef struct {
    lie_deepseek41_hc_prepare_request prepare;
    lie_deepseek41_attention_project_buffers attention;
    lie_deepseek41_hc_expand_buffers expand;
} lie_deepseek41_hc_attention_binding;

/* A model layer consumes the residual after any Engram addition.
 * Layer zero uses the initial pre coefficients; later layers borrow
 * the preceding FFN split. hc.split is the attention split and remains
 * live for the FFN input. */
bool lie_deepseek41_hc_attention_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_hc_attention_buffers *,
    lie_deepseek41_hc_attention_binding *out);
bool lie_hip_deepseek41_hc_attention(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_hc_attention_buffers *,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
