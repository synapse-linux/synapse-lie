/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_engram_stage.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_engram_stage_plan_make(uint32_t rows, lie_deepseek41_engram_stage_plan *out) {
    if (!out || !rows || rows > 8192u)
        return false;
    const size_t in = (size_t)rows * LIE_DEEPSEEK41_ENGRAM_INPUT;
    const size_t channels = LIE_DEEPSEEK41_ENGRAM_CHANNELS * LIE_DEEPSEEK41_ENGRAM_HIDDEN;
    const size_t weights = LIE_DEEPSEEK41_ENGRAM_INPUT * LIE_DEEPSEEK41_ENGRAM_OUTPUT;
    *out = (lie_deepseek41_engram_stage_plan){
        .bytes = {
            [LIE_ENGRAM_EMBEDDINGS] = in * sizeof(float),
            [LIE_ENGRAM_PROJECTION] = weights * sizeof(uint16_t),
            [LIE_ENGRAM_Q_NORM] = channels * sizeof(float),
            [LIE_ENGRAM_K_NORM] = channels * sizeof(float),
            [LIE_ENGRAM_RESIDUAL] = rows * channels * sizeof(float),
            [LIE_ENGRAM_PROJECTED] = (size_t)rows * LIE_DEEPSEEK41_ENGRAM_OUTPUT * sizeof(float),
            [LIE_ENGRAM_HALF_INPUT] = rows > 1 ? in * sizeof(uint16_t) : 0,
            [LIE_ENGRAM_TEXT_MASK] = rows
        },
        .singleton = {(uint32_t)LIE_DEEPSEEK41_ENGRAM_OUTPUT / 32u, 1, 1, 1024},
        .convert = {rows > 1 ? (uint32_t)((in + 255) / 256) : 0, 1, 1, 256},
        .gate = {rows, 1, 1, 128}
    };
    return true;
}

bool lie_deepseek41_engram_stage_bind(uint32_t rows, const lie_deepseek41_engram_buffers *buffers,
                                     lie_deepseek41_engram_stage_plan *out) {
    lie_deepseek41_engram_stage_plan plan;
    if (!buffers || !out || !lie_deepseek41_engram_stage_plan_make(rows, &plan))
        return false;
    if (!buffers->field[LIE_ENGRAM_TEXT_MASK].data) {
        if (buffers->field[LIE_ENGRAM_TEXT_MASK].bytes)
            return false;
        plan.bytes[LIE_ENGRAM_TEXT_MASK] = 0;
    }
    const size_t alignment[] = {
        _Alignof(float), _Alignof(uint16_t), _Alignof(float), _Alignof(float),
        _Alignof(float), _Alignof(float), _Alignof(uint16_t), 1
    };
    if (!lie_deepseek41_spans_valid(buffers->field, plan.bytes, alignment, LIE_ENGRAM_STAGE_FIELD_COUNT))
        return false;
    *out = plan;
    return true;
}
