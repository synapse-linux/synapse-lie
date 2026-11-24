/* SPDX-License-Identifier: MIT */
#include "reference_head_trace.h"
#include <math.h>
#include <string.h>

bool lie_qual_reference_head_independent(const lie_qual_reference_head_trace *trace,
                                        const float *logits, size_t logit_count) {
    if (!trace || trace->failed || trace->rows != 2 || !logits ||
        logit_count < LIE_QUAL_HEAD_WIDTH) return false;
    /* R1286 returned the start of the logit vector at the second stream.
     * Reject an entire stream matching that prefix at any stream boundary. */
    const size_t block = sizeof(trace->mixed);
    for (size_t s = 0; s < LIE_QUAL_HEAD_STREAMS; ++s)
        if (!memcmp(trace->residual + s * LIE_QUAL_HEAD_WIDTH, logits, block)) return false;
    return memcmp(trace->mixed, logits, block) != 0;
}

bool lie_qual_reference_head_callback(struct ggml_tensor *tensor, bool ask, void *data) {
    lie_qual_reference_head_trace *trace = data;
    if (!trace || trace->failed) return false;
    if (!trace->active) return !ask;
    if (!tensor || !memchr(tensor->name, 0, sizeof(tensor->name))) goto fail;

    const bool residual = strcmp(tensor->name, "l_last-47") == 0;
    if (!residual && strcmp(tensor->name, "result_norm") != 0) return !ask;
    const int streams = residual ? LIE_QUAL_HEAD_STREAMS : 1;
    const size_t count = (size_t)streams * LIE_QUAL_HEAD_WIDTH;
    if (trace->rows != (residual ? 0u : 1u) ||
        tensor->type != GGML_TYPE_F32 || tensor->ne[0] != LIE_QUAL_HEAD_WIDTH ||
        tensor->ne[1] != streams || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        tensor->nb[0] != sizeof(float) ||
        (residual && tensor->nb[1] != LIE_QUAL_HEAD_WIDTH * sizeof(float)) ||
        ggml_nbytes(tensor) != count * sizeof(float)) goto fail;
    if (ask) return true;
    if (!tensor->data || !tensor->buffer || ggml_backend_buffer_is_host(tensor->buffer)) goto fail;
    float *row = residual ? trace->residual : trace->mixed;
    ggml_backend_tensor_get(tensor, row, 0, count * sizeof(float));
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(row[i])) goto fail;
    ++trace->rows;
    return true;
fail:
    trace->failed = true;
    return false;
}
