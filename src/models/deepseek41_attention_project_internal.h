/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ATTENTION_PROJECT_INTERNAL_H
#define LIE_DEEPSEEK41_ATTENTION_PROJECT_INTERNAL_H
#include "lie/deepseek41_attention_project.h"

/* Also validates the caller's borrowed live spans against the whole layer. */
bool lie_deepseek41_attention_project_bind_live(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_attention_layer_request *, const lie_deepseek41_attention_project_buffers *,
    const lie_deepseek41_device_span *live, size_t live_count,
    lie_deepseek41_attention_project_binding *out);
#endif
