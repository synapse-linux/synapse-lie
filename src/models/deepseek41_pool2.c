/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_pool2.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_pool2_plan_make(const lie_deepseek41_pool2_request *r,
                                   lie_deepseek41_pool2_plan *out) {
    const uint32_t threads = 256u;
    if (!r || !out || !r->width || r->width > 8192u || !r->rows ||
        r->start >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->start ||
        SIZE_MAX / sizeof(float) / r->width < r->rows)
        return false;
    const uint32_t pairs = (r->rows + (r->start & 1u)) / 2u;
    const uint32_t last_even = (r->start + r->rows - 1u) & ~1u;
    const size_t elements = (size_t)pairs * r->width;
    const size_t bytes = (size_t)r->width * sizeof(float);
    const uint32_t carry_row = last_even >= r->start ? last_even - r->start : UINT32_MAX;
    *out = (lie_deepseek41_pool2_plan){
        .pairs = pairs, .output_at = r->start / 2u, .carry_row = carry_row,
        .input_bytes = bytes * r->rows, .carry_bytes = bytes,
        .output_bytes = elements * sizeof(float),
        .pool = {(uint32_t)((elements + threads - 1u) / threads), 1, 1, threads},
        .carry = {carry_row == UINT32_MAX ? 0u : (r->width + threads - 1u) / threads,
                  1, 1, threads}
    };
    return true;
}

bool lie_deepseek41_pool2_bind(const lie_deepseek41_pool2_request *r,
    const lie_deepseek41_pool2_buffers *b, lie_deepseek41_pool2_plan *out) {
    lie_deepseek41_pool2_plan plan;
    if (!b || !out || !lie_deepseek41_pool2_plan_make(r, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {b->kv, b->scores, b->previous_kv, b->previous_scores, b->output};
    const size_t need[] = {plan.input_bytes, plan.input_bytes, plan.carry_bytes, plan.carry_bytes, plan.output_bytes};
    const size_t alignment[] = {_Alignof(float), _Alignof(float), _Alignof(float), _Alignof(float), _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, need, alignment, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = plan;
    return true;
}
