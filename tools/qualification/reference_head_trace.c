/* SPDX-License-Identifier: MIT */
#include "reference_head_trace.h"
#include <math.h>
#include <string.h>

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
