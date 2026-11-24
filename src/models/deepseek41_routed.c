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

lie_status lie_deepseek41_routed_slots_bind(const lie_deepseek41_gguf_catalog *catalog,
    uint64_t model_domain, uint32_t layer, const uint32_t *keys, uint32_t count, const lie_expert_view *view,
    const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS], lie_deepseek41_routed_slot *out, uint32_t capacity,
    lie_error *error) {
    if (!keys || !view || !out || layer >= LIE_DEEPSEEK41_LAYERS || !count || view->count != count) {
        if (error)
            snprintf(error->message, sizeof(error->message), "Invalid DeepSeek V4.1 routed window view");
        return LIE_INVALID;
    }
    if (capacity < count) {
        if (error)
            snprintf(error->message, sizeof(error->message), "DeepSeek V4.1 routed window staging is too small");
        return LIE_BUFFER_SMALL;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (keys[i] / LIE_DEEPSEEK41_EXPERTS != layer) {
            if (error)
                snprintf(error->message, sizeof(error->message), "DeepSeek V4.1 routed window key belongs to another layer");
            return LIE_INVALID;
        }
        const lie_status status = lie_deepseek41_routed_slot_bind(
            catalog, model_domain, keys[i], view, i, arena_bytes, out + i, error);
        if (status != LIE_OK)
            return status;
    }
    return LIE_OK;
}

static bool window_plan(uint32_t rows, uint32_t first, uint32_t count, lie_deepseek41_routed_plan *out) {
    const uint32_t in_blocks = LIE_DEEPSEEK41_HIDDEN / LIE_DEEPSEEK41_ROUTED_QK;
    const uint32_t active = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    if (!out || !rows || rows > 65535u || first >= rows * active || !count || count > rows * active - first)
        return false;
    const uint32_t end = first + count;
    const uint32_t first_row = first / active;
    const uint32_t touched = (end - 1u) / active - first_row + 1u;
    const bool carry_in = first % active != 0u, carry_out = end % active != 0u;
    const bool split_tail = carry_in && carry_out && touched > 1u;
    const uint64_t middle = (uint64_t)count * LIE_DEEPSEEK41_EXPERT_WIDTH * sizeof(float);
    if (middle > SIZE_MAX)
        return false;
    const size_t normalized = (size_t)rows * LIE_DEEPSEEK41_HIDDEN * sizeof(float);
    *out = (lie_deepseek41_routed_plan){
        .normalized_bytes = normalized,
        .weight_bytes = (size_t)rows * active * sizeof(float),
        .slot_bytes = (size_t)count * sizeof(lie_deepseek41_routed_slot),
        .input_q8_bytes = (size_t)touched * in_blocks * LIE_DEEPSEEK41_ROUTED_Q8_BYTES,
        .middle_bytes = (size_t)middle,
        .output_bytes = normalized,
        .carry_bytes = (carry_in || carry_out) ? (size_t)LIE_DEEPSEEK41_HIDDEN * 32u * sizeof(float) : 0u,
        .first_row = first_row,
        .quantize = {in_blocks, touched, 1u, LIE_DEEPSEEK41_ROUTED_QK},
        .gate_up = {LIE_DEEPSEEK41_EXPERT_WIDTH / LIE_DEEPSEEK41_ROUTED_GATE_ROWS, touched,
                    active, LIE_DEEPSEEK41_ROUTED_THREADS},
        .down = {LIE_DEEPSEEK41_HIDDEN / LIE_DEEPSEEK41_ROUTED_DOWN_ROWS, touched - split_tail, 1u,
                 LIE_DEEPSEEK41_ROUTED_THREADS},
        .down_tail = split_tail ? (lie_gpu_launch_grid){
            LIE_DEEPSEEK41_HIDDEN / LIE_DEEPSEEK41_ROUTED_DOWN_ROWS, 1u, 1u, LIE_DEEPSEEK41_ROUTED_THREADS
        } : (lie_gpu_launch_grid){0}
    };
    return true;
}

bool lie_deepseek41_routed_plan_make(uint32_t rows, lie_deepseek41_routed_plan *out) {
    return window_plan(rows, 0u, rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN, out);
}

bool lie_deepseek41_routed_window_storage(uint32_t rows, uint32_t capacity, lie_deepseek41_routed_plan *out) {
    if (!rows || rows > 65535u)
        return false;
    const uint32_t total = rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    if (!capacity || capacity > total)
        return false;
    const uint32_t max_start = total - capacity;
    const uint32_t last_lane = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN - 1u;
    if (!window_plan(rows, max_start < last_lane ? max_start : last_lane, capacity, out))
        return false;
    out->carry_bytes = (size_t)LIE_DEEPSEEK41_HIDDEN * 32u * sizeof(float);
    /* Storage geometry is reusable across windows. Launches depend on the
     * window start and count and must be built by window_bind. */
    out->first_row = 0u;
    out->quantize = out->gate_up = out->down = out->down_tail = (lie_gpu_launch_grid){0};
    return true;
}

bool lie_deepseek41_routed_window_bind(uint32_t rows, uint32_t first, uint32_t count,
    const lie_deepseek41_routed_buffers *b,
    lie_deepseek41_routed_plan *out) {
    lie_deepseek41_routed_plan p;
    if (!b || !out || !window_plan(rows, first, count, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->normalized, b->weights, b->slots, b->input_q8, b->middle, b->output, b->lane_carry
    };
    const size_t need[] = {
        p.normalized_bytes, p.weight_bytes, p.slot_bytes, p.input_q8_bytes, p.middle_bytes, p.output_bytes, p.carry_bytes
    };
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, _Alignof(lie_deepseek41_routed_slot), f32, f32, f32, f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_routed_bind(uint32_t rows, const lie_deepseek41_routed_buffers *b,
    lie_deepseek41_routed_plan *out) {
    return lie_deepseek41_routed_window_bind(rows, 0u, rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN, b, out);
}
