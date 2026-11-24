/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_hc_attention.h"

bool lie_hip_deepseek41_hc_attention(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_hc_attention_buffers *b,
    void *stream) {
    lie_deepseek41_hc_attention_binding p;
    if (!lie_deepseek41_hc_attention_bind(catalog, r, b, &p))
        return false;
    const lie_deepseek41_hc_expand_request expand = {.rows = r->rows};
    return lie_hip_deepseek41_hc_prepare(&p.prepare, &b->hc, stream) &&
           lie_hip_deepseek41_attention_project(catalog, r, &p.attention, stream) &&
           lie_hip_deepseek41_hc_expand(&expand, &p.expand, stream);
}
