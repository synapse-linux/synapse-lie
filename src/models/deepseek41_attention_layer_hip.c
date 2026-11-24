// SPDX-License-Identifier: MIT
#include "lie/deepseek41_attention_layer.h"

bool lie_hip_deepseek41_attention_layer(const lie_deepseek41_config *config,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_layer_buffers *b,
    void *stream) {
    lie_deepseek41_attention_layer_binding p;
    if (!lie_deepseek41_attention_layer_bind(config, r, b, &p))
        return false;
    return lie_hip_deepseek41_rope(&p.query_rope, b->query, stream) &&
           lie_hip_deepseek41_kv_raw_prepare(&p.layer.raw, &b->raw, stream) &&
           (!p.layer.publish.rows || lie_hip_deepseek41_kv_publish(&p.layer.publish, &b->publish, stream)) &&
           (!p.layer.refresh_selection || lie_hip_deepseek41_index_batch(&p.index, &p.index_buffers, stream)) &&
           lie_hip_deepseek41_attention(&p.layer.attention, &p.attention_buffers, stream) &&
           lie_hip_deepseek41_rope(&p.output_rope, b->output, stream) &&
           lie_hip_deepseek41_kv_raw_finish(&p.layer.raw, &b->raw, stream);
}
