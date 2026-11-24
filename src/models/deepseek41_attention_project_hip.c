/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention_project.h"

static bool enqueue(const lie_deepseek41_attention_operator *op, void *stream) {
    return op->norm ? lie_hip_deepseek41_rms(&op->request.rms, &op->buffers, stream)
                    : lie_hip_deepseek41_dense(&op->request.matrix, &op->buffers, stream);
}

bool lie_hip_deepseek41_attention_project(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_project_buffers *b,
    void *stream) {
    lie_deepseek41_attention_project_binding p;
    if (!lie_deepseek41_attention_project_bind(catalog, r, b, &p))
        return false;
    for (uint32_t i = 0; i < p.before_count; ++i)
        if (!enqueue(&p.before[i], stream))
            return false;
    return lie_hip_deepseek41_attention_layer(&catalog->config, r, &p.layer, stream) &&
           enqueue(&p.after[0], stream) && enqueue(&p.after[1], stream);
}
