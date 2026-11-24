/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_token_io.h"

bool lie_hip_deepseek41_readout(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_readout_request *r, const lie_deepseek41_readout_buffers *b, void *stream) {
    lie_deepseek41_readout_plan p;
    if (!lie_deepseek41_readout_bind(c, r, b, &p))
        return false;
    const lie_deepseek41_dense_buffers normalize = {b->hc.collapsed, b->norm, b->normalized};
    const lie_deepseek41_dense_buffers project = {b->normalized, b->head, b->logits};
    return lie_hip_deepseek41_hc_collapse(&p.collapse, &b->hc, stream) &&
           lie_hip_deepseek41_rms(&p.normalize, &normalize, stream) &&
           lie_hip_deepseek41_dense(&p.project, &project, stream);
}
