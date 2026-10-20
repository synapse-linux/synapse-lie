/* SPDX-License-Identifier: MIT */
#include "lie/qwen_token_ops.h"
#include "lie/gguf.h"
#include <limits.h>
static bool span(uint64_t rows, uint64_t columns, size_t bytes) {
    return columns && rows <= SIZE_MAX / bytes / columns;
}
bool lie_qwen_token_plan_make(lie_qwen_token_operation op, const lie_qwen_token_shape *s,
                              lie_qwen_token_plan *out) {
    if (!s || !out || !s->rows)
        return false;
    lie_qwen_token_plan p = {0};
    p.operation = op;
    p.grid = (lie_qwen_launch_grid){s->rows, 1, 1, 256};
    switch (op) {
    case LIE_QWEN_TOKEN_EMBED:
        if (!s->width || !s->streams || !span(s->rows, (uint64_t)s->width * s->streams, 4))
            return false;
        if (s->storage_type != LIE_GGUF_F32 && s->storage_type != LIE_GGUF_F16 &&
            s->storage_type != LIE_GGUF_BF16 && s->storage_type != LIE_GGUF_Q8_0)
            return false;
        if (s->storage_type == LIE_GGUF_Q8_0 && s->width % 32)
            return false;
        break;
    case LIE_QWEN_TOKEN_RMS:
        if (!s->width || !s->groups || s->width % s->groups ||
            (uint64_t)s->rows * s->groups > UINT32_MAX || !span(s->rows, s->width, 4))
            return false;
        p.grid.x = s->rows * s->groups;
        p.group_dim = s->width / s->groups;
        break;
    case LIE_QWEN_TOKEN_ROUTER:
        if (!s->experts || s->experts > 1024 || !s->used || s->used > 32 || s->used > s->experts ||
            s->stride < s->experts || (uint64_t)s->rows * s->used > UINT32_MAX ||
            !span(s->rows, s->stride, 4))
            return false;
        p.max_experts = s->experts <= 512 ? 512 : 1024;
        break;
    case LIE_QWEN_TOKEN_EXPERT_COUNTS:
        if (!s->used || !s->experts || SIZE_MAX / (size_t)s->experts < sizeof(uint32_t) ||
            (uint64_t)s->rows * s->used > UINT32_MAX - 255u)
            return false;
        p.slots = (size_t)s->rows * s->used;
        p.count_bytes = (size_t)s->experts * sizeof(uint32_t);
        p.grid.x = (uint32_t)((p.slots + 255) / 256);
        break;
    case LIE_QWEN_TOKEN_MOE_SCALAR:
    case LIE_QWEN_TOKEN_MOE_VEC4:
    case LIE_QWEN_TOKEN_MOE_HALF:
        if (!s->width || !s->used || !s->stride || (uint64_t)s->rows * s->used > UINT32_MAX ||
            !span((uint64_t)s->rows * s->used, s->width, 4) || !span(s->rows, s->stride, 4))
            return false;
        if (op == LIE_QWEN_TOKEN_MOE_HALF && s->width % 4)
            return false;
        if (op == LIE_QWEN_TOKEN_MOE_VEC4 && s->width % 4)
            p.operation = LIE_QWEN_TOKEN_MOE_SCALAR;
        p.grid.y =
            (uint32_t)(((uint64_t)s->width / (p.operation == LIE_QWEN_TOKEN_MOE_SCALAR ? 1 : 4) +
                        255) /
                       256);
        break;
    case LIE_QWEN_TOKEN_MTP_HIDDEN:
    case LIE_QWEN_TOKEN_MTP_HIDDEN_VEC4:
        if (!s->width || !span(s->rows, s->width, 4))
            return false;
        if (op == LIE_QWEN_TOKEN_MTP_HIDDEN_VEC4) {
            if (s->width % 4)
                p.operation = LIE_QWEN_TOKEN_MTP_HIDDEN;
            else
                p.grid.y = (uint32_t)(((uint64_t)s->width / 4 + 255) / 256);
        }
        break;
    case LIE_QWEN_TOKEN_MTP_EMBED:
    case LIE_QWEN_TOKEN_MTP_EMBED_VEC4:
        if (!s->width || !s->streams || (uint64_t)s->width * s->streams > UINT32_MAX ||
            !span(s->rows, (uint64_t)s->width * s->streams, 4))
            return false;
        if (op == LIE_QWEN_TOKEN_MTP_EMBED_VEC4) {
            if (s->width % 4)
                p.operation = LIE_QWEN_TOKEN_MTP_EMBED;
            else
                p.grid.y = (uint32_t)(((uint64_t)s->width * s->streams / 4 + 255) / 256);
        }
        break;
    default:
        return false;
    }
    *out = p;
    return true;
}
uint32_t lie_qwen_hc_inject_parts(uint32_t hidden, bool vec4) {
    uint64_t n = hidden;
    if (vec4)
        n = (n + 3) / 4;
    return (uint32_t)((n + 255) / 256);
}

bool lie_qwen_router_topk_rows_candidate(const lie_qwen_token_shape *s, uint32_t max_rows,
                                         bool prefill) {
    lie_qwen_token_plan plan;
    return s && !prefill && s->rows >= 2 && s->rows <= 8 && s->rows <= max_rows &&
           s->experts == 512 && s->used == 10 && s->stride == 513 &&
           lie_qwen_token_plan_make(LIE_QWEN_TOKEN_ROUTER, s, &plan);
}
