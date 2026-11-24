/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_dense.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_dense_plan_make(const lie_deepseek41_dense_request *r,
                                    lie_deepseek41_dense_plan *out) {
    if (!r || !out || !r->inputs || r->inputs > LIE_DEEPSEEK41_HEADS * LIE_DEEPSEEK41_HEAD_WIDTH ||
        !r->outputs || !r->rows || r->rows > 65535u || !r->groups || r->groups > LIE_DEEPSEEK41_OUTPUT_GROUPS)
        return false;
    size_t alignment;
    switch (r->type) {
    case LIE_GGUF_F32: alignment = _Alignof(float); break;
    case LIE_GGUF_F16:
    case LIE_GGUF_Q8_0: alignment = _Alignof(uint16_t); break;
    default: return false;
    }
    uint32_t block, bytes;
    if (lie_gguf_type_geometry(r->type, &block, &bytes, NULL) != LIE_OK || r->inputs % block)
        return false;

    const uint64_t weight_row = (uint64_t)(r->inputs / block) * bytes;
    const uint64_t input = (uint64_t)r->rows * r->groups * r->inputs * sizeof(float);
    const uint64_t output = (uint64_t)r->rows * r->groups * r->outputs * sizeof(float);
    const uint64_t weight = weight_row * r->groups * r->outputs;
    if (input > SIZE_MAX || output > SIZE_MAX || weight > SIZE_MAX)
        return false;
    const bool ordered = r->type == LIE_GGUF_F16 && r->rows == 1u && r->inputs > 8192u;
    const uint32_t waves = ordered ? 1u : (r->inputs <= 8192u ? 32u : 8u);
    *out = (lie_deepseek41_dense_plan){
        .input_bytes = (size_t)input, .output_bytes = (size_t)output,
        .weight_bytes = (size_t)weight, .weight_row_bytes = (size_t)weight_row,
        .shared_bytes = waves == 32u ? (size_t)r->inputs * sizeof(float) : 0u,
        .weight_alignment = alignment,
        .grid = {(r->outputs - 1u) / waves + 1u, r->rows, r->groups, 32u * waves}
    };
    return true;
}

bool lie_deepseek41_dense_bind(const lie_deepseek41_dense_request *r,
    const lie_deepseek41_dense_buffers *b, lie_deepseek41_dense_plan *out) {
    lie_deepseek41_dense_plan p;
    if (!b || !out || !lie_deepseek41_dense_plan_make(r, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {b->input, b->weights, b->output};
    const size_t sizes[] = {p.input_bytes, p.weight_bytes, p.output_bytes};
    const size_t alignment[] = {_Alignof(float), p.weight_alignment, _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, sizes, alignment, 3))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_rms_bind(const lie_deepseek41_rms_request *r,
    const lie_deepseek41_dense_buffers *b, lie_deepseek41_rms_plan *out) {
    if (!r || !b || !out || !r->width || !r->rows || r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->width > LIE_DEEPSEEK41_HEADS * LIE_DEEPSEEK41_HEAD_WIDTH)
        return false;
    const uint64_t row_bytes = (uint64_t)r->width * sizeof(float);
    const uint64_t bytes = (uint64_t)r->rows * row_bytes;
    if (bytes > SIZE_MAX || b->output.bytes < bytes)
        return false;
    const lie_deepseek41_device_span spans[] = {b->input, b->weights, b->output};
    const size_t weight_bytes = r->weighted ? (size_t)row_bytes : 0u;
    const size_t need[] = {(size_t)bytes, weight_bytes, b->input.data == b->output.data ? 0u : (size_t)bytes};
    const size_t alignment[] = {_Alignof(float), _Alignof(float), _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 3))
        return false;
    *out = (lie_deepseek41_rms_plan){
        .data_bytes = (size_t)bytes, .weight_bytes = weight_bytes,
        .grid = {r->rows, 1u, 1u, 256u}
    };
    return true;
}
