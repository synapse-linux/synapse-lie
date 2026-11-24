/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_routed.h"
#include "deepseek41_device_internal.h"
#include "deepseek41_routed_internal.h"
#include <stdio.h>

lie_status lie_deepseek41_routed_slot_bind(const lie_deepseek41_gguf_catalog *catalog,
    uint64_t model_domain, uint32_t key, const lie_expert_view *view, uint32_t route,
    const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS], lie_deepseek41_routed_slot *out,
    lie_error *error) {
    if (!out) {
        if (error)
            snprintf(error->message, sizeof(error->message), "Missing DeepSeek V4.1 routed slot destination");
        return LIE_INVALID;
    }
    lie_deepseek41_expert_operand operand;
    const lie_status status = lie_deepseek41_expert_operand_project(
        catalog, model_domain, key, view, route, arena_bytes, &operand, error);
    if (status != LIE_OK)
        return status;
    for (size_t p = 0; p < LIE_DEEPSEEK41_EXPERT_PARTS; ++p) {
        const lie_deepseek41_expert_part_plan *part = &operand.format[p];
        const bool down = p == 2u;
        const uint32_t block_bytes = down ? LIE_DEEPSEEK41_ROUTED_Q2_BYTES : LIE_DEEPSEEK41_ROUTED_IQ2_BYTES;
        const uint32_t columns = down ? LIE_DEEPSEEK41_EXPERT_WIDTH : LIE_DEEPSEEK41_HIDDEN;
        const uint32_t rows = down ? LIE_DEEPSEEK41_HIDDEN : LIE_DEEPSEEK41_EXPERT_WIDTH;
        const uint32_t alignment = down ? _Alignof(uint32_t) : _Alignof(uint16_t);
        if (part->type != (down ? LIE_GGUF_Q2_K : LIE_GGUF_IQ2_XXS) ||
            part->block_elements != LIE_DEEPSEEK41_ROUTED_QK || part->block_bytes != block_bytes ||
            part->columns != columns || part->rows != rows ||
            part->bytes != (uint64_t)rows * (columns / LIE_DEEPSEEK41_ROUTED_QK) * block_bytes ||
            (uintptr_t)operand.part[p] % alignment) {
            if (error)
                snprintf(error->message, sizeof(error->message), "Unsupported DeepSeek V4.1 routed operand part %zu", p);
            return LIE_UNSUPPORTED;
        }
    }
    *out = (lie_deepseek41_routed_slot){operand.part[0], operand.part[1], operand.part[2]};
    return LIE_OK;
}

bool lie_deepseek41_routed_plan_make(uint32_t rows, lie_deepseek41_routed_plan *out) {
    const uint32_t in_blocks = LIE_DEEPSEEK41_HIDDEN / LIE_DEEPSEEK41_ROUTED_QK;
    const uint32_t active = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const uint64_t middle = (uint64_t)rows * active * LIE_DEEPSEEK41_EXPERT_WIDTH * sizeof(float);
    if (!out || !rows || rows > 65535u || middle > SIZE_MAX)
        return false;
    const size_t normalized = (size_t)rows * LIE_DEEPSEEK41_HIDDEN * sizeof(float);
    *out = (lie_deepseek41_routed_plan){
        .normalized_bytes = normalized,
        .weight_bytes = (size_t)rows * active * sizeof(float),
        .slot_bytes = (size_t)rows * active * sizeof(lie_deepseek41_routed_slot),
        .input_q8_bytes = (size_t)rows * in_blocks * LIE_DEEPSEEK41_ROUTED_Q8_BYTES,
        .middle_bytes = (size_t)middle,
        .output_bytes = normalized,
        .quantize = {in_blocks, rows, 1u, LIE_DEEPSEEK41_ROUTED_QK},
        .gate_up = {LIE_DEEPSEEK41_EXPERT_WIDTH / LIE_DEEPSEEK41_ROUTED_GATE_ROWS, rows,
                    active, LIE_DEEPSEEK41_ROUTED_THREADS},
        .down = {LIE_DEEPSEEK41_HIDDEN / LIE_DEEPSEEK41_ROUTED_DOWN_ROWS, rows, 1u, LIE_DEEPSEEK41_ROUTED_THREADS}
    };
    return true;
}

bool lie_deepseek41_routed_bind(uint32_t rows, const lie_deepseek41_routed_buffers *b,
    lie_deepseek41_routed_plan *out) {
    lie_deepseek41_routed_plan p;
    if (!b || !out || !lie_deepseek41_routed_plan_make(rows, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->normalized, b->weights, b->slots, b->input_q8, b->middle, b->output
    };
    const size_t need[] = {
        p.normalized_bytes, p.weight_bytes, p.slot_bytes, p.input_q8_bytes, p.middle_bytes, p.output_bytes
    };
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, _Alignof(lie_deepseek41_routed_slot), f32, f32, f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}
